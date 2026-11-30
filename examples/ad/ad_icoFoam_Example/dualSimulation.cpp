// SPDX-FileCopyrightText: 2026 NeoN authors
// SPDX-License-Identifier: MIT

#include "lidDrivenCavity.hpp"
#include "NeoN/core/initialization.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <thread>
#include <vector>

namespace
{
namespace fs = std::filesystem;
using cavityExample::scalar;
using Dual = NeoN::ad::Scalar;
static_assert(Dual::nDeriv >= 1);

// User settings. The forward-run configuration is read from the reference summary.
struct Options
{
    fs::path reference = "results/forwardSim";
    fs::path output = "results/dualSim";
    scalar initialLidSpeed = scalar(0.5);
    scalar learningRate = 2;
    scalar lossTolerance = scalar(1e-8);
    int maxIterations = 30; // Includes the first active evaluation, before any updates.
    int maxBacktracks = 12;
    int cooldownMs = 2000; // Before each forward evaluation, including line-search trials.
    int stepCooldownMs = 0; // Also pause every 25 physical steps.
    scalar velocityScale = 1;
    scalar pressureScale = 1;
    scalar pressureWeight = 1; // Zero selects a velocity-only objective.
    bool checkGradient = false;
};

scalar number(const std::string& text)
{
    size_t end = 0;
    const scalar value = static_cast<scalar>(std::stod(text, &end));
    if (end != text.size() || !std::isfinite(value))
        throw std::invalid_argument("Expected a finite number: " + text);
    return value;
}

int integer(const std::string& text)
{
    size_t end = 0;
    const int value = std::stoi(text, &end);
    if (end != text.size()) throw std::invalid_argument("Expected an integer: " + text);
    return value;
}

Options parse(int argc, char** argv)
{
    Options options;
    for (int i = 1; i < argc; ++i)
    {
        const std::string key = argv[i];
        if (key == "--check-gradient") { options.checkGradient = true; continue; }
        if (i + 1 == argc) throw std::invalid_argument("Missing value for " + key);
        const std::string value = argv[++i];
        if (key == "--reference") options.reference = value;
        else if (key == "--output") options.output = value;
        else if (key == "--initial-lid-speed") options.initialLidSpeed = number(value);
        else if (key == "--learning-rate") options.learningRate = number(value);
        else if (key == "--loss-tolerance") options.lossTolerance = number(value);
        else if (key == "--max-iterations") options.maxIterations = integer(value);
        else if (key == "--cooldown-ms") options.cooldownMs = integer(value);
        else if (key == "--step-cooldown-ms") options.stepCooldownMs = integer(value);
        else if (key == "--pressure-weight") options.pressureWeight = number(value);
        else throw std::invalid_argument("Unknown option: " + key);
    }
    for (const scalar value : {options.initialLidSpeed, options.learningRate, options.lossTolerance,
                              options.velocityScale, options.pressureScale, options.pressureWeight})
        if (!std::isfinite(value)) throw std::invalid_argument("Settings must be finite");
    if (options.learningRate <= 0 || options.lossTolerance < 0 || options.maxIterations < 1
        || options.maxBacktracks < 1 || options.cooldownMs < 0 || options.stepCooldownMs < 0
        || options.velocityScale <= 0 || options.pressureScale <= 0 || options.pressureWeight < 0)
        throw std::invalid_argument("Invalid rate, tolerance, iteration count, cooldown or loss scale");
    if (fs::weakly_canonical(options.output) == fs::weakly_canonical(options.reference))
        throw std::invalid_argument("Output must differ from the reference directory");
    return options;
}

// The forward driver emits numeric CSV without quoting. Validate that exact format.
class CsvReader
{
public:
    explicit CsvReader(const fs::path& path) : path_(path), stream_(path)
    {
        if (!stream_) throw std::runtime_error("Cannot open reference: " + path.string());
        std::string header;
        if (!std::getline(stream_, header)) fail("missing header");
        const auto names = split(header);
        for (size_t i = 0; i < names.size(); ++i)
            if (names[i].empty() || !columns_.emplace(names[i], i).second)
                fail("empty or duplicate column name");
    }

    bool next()
    {
        std::string line;
        if (!std::getline(stream_, line))
        {
            if (stream_.bad()) fail("read error");
            return false;
        }
        row_ = split(line);
        if (row_.size() != columns_.size()) fail("row has an unexpected column count");
        return true;
    }

    const std::string& get(const std::string& column) const
    {
        const auto it = columns_.find(column);
        if (it == columns_.end()) fail("missing column " + column);
        return row_.at(it->second);
    }

private:
    static std::vector<std::string> split(std::string line)
    {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream input(line);
        std::vector<std::string> result;
        std::string entry;
        while (std::getline(input, entry, ',')) result.push_back(entry);
        return result;
    }

    [[noreturn]] void fail(const std::string& reason) const
    {
        throw std::runtime_error("Invalid reference CSV " + path_.string() + ": " + reason);
    }

    fs::path path_;
    std::ifstream stream_;
    std::map<std::string, size_t> columns_;
    std::vector<std::string> row_;
};

bool close(scalar a, scalar b)
{
    return std::abs(a - b) <= scalar(100) * std::numeric_limits<scalar>::epsilon()
        * (scalar(1) + std::max(std::abs(a), std::abs(b)));
}

std::string indexedName(const char* prefix, int index)
{
    std::ostringstream name;
    name << prefix << std::setfill('0') << std::setw(6) << index << ".csv";
    return name.str();
}

struct Reference
{
    cavityExample::Config config;
    scalar viscosity;
    scalar finalTime;
    std::vector<NeoN::Vec3> centres;
    std::vector<NeoN::Vec3> velocity;
    std::vector<scalar> pressure;
};

Reference readReference(const fs::path& directory)
{
    Reference reference;
    CsvReader summary(directory / "summary.csv");
    if (!summary.next()) throw std::runtime_error("Reference summary has no data row");
    auto& config = reference.config;
    config.nx = integer(summary.get("nx"));
    config.ny = integer(summary.get("ny"));
    config.steps = integer(summary.get("final_step"));
    config.dt = number(summary.get("dt"));
    config.correctors = integer(summary.get("correctors"));
    reference.viscosity = number(summary.get("nu"));
    reference.finalTime = number(summary.get("final_time"));
    if (integer(summary.get("nz")) != 1 || summary.next())
        throw std::runtime_error("Reference summary must describe one single-layer run");
    const auto cells = static_cast<long long>(config.nx) * config.ny;
    if (config.nx < 2 || config.ny < 2 || cells > std::numeric_limits<int>::max() / 4
        || config.steps < 1 || config.correctors < 1 || config.dt <= 0 || reference.viscosity <= 0
        || !std::isfinite(config.dt * config.steps)
        || !close(reference.finalTime, config.dt * config.steps))
        throw std::runtime_error("Invalid or inconsistent reference simulation settings");

    // Use summary.final_step, never a directory scan that could select a stale snapshot.
    CsvReader field(directory / indexedName("step_", config.steps));
    while (field.next())
    {
        const auto cell = static_cast<long long>(reference.pressure.size());
        if (cell >= cells || integer(field.get("cell")) != cell
            || integer(field.get("i")) != cell % config.nx
            || integer(field.get("j")) != cell / config.nx
            || integer(field.get("step")) != config.steps
            || !close(number(field.get("time")), reference.finalTime))
            throw std::runtime_error("Reference cells or snapshot step/time are inconsistent");
        reference.centres.emplace_back(number(field.get("x")), number(field.get("y")),
                                       number(field.get("z")));
        reference.velocity.emplace_back(number(field.get("u")), number(field.get("v")),
                                        number(field.get("w")));
        reference.pressure.push_back(number(field.get("p")));
    }
    if (static_cast<long long>(reference.pressure.size()) != cells)
        throw std::runtime_error("Reference snapshot has an unexpected number of cells");
    return reference;
}

std::ofstream outputFile(const fs::path& path)
{
    std::ofstream stream;
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream.open(path);
    stream << std::setprecision(std::numeric_limits<scalar>::max_digits10);
    return stream;
}

template<typename T>
struct Loss
{
    T velocity;
    T pressure;
    T total() const { return velocity + pressure; }
};

template<typename T>
Loss<T> loss(const Options& options, const Reference& reference,
             const cavityExample::Result<T>& result)
{
    if (result.velocity.size() != static_cast<NeoN::localIdx>(reference.pressure.size())
        || result.finalStep.step != reference.config.steps
        || !close(result.finalStep.time, reference.finalTime))
        throw std::runtime_error("Active/passive simulation does not match the reference schedule");
    T velocityLoss(0), pressureLoss(0);
    for (NeoN::localIdx cell = 0; cell < result.velocity.size(); ++cell)
    {
        for (size_t component = 0; component < 3; ++component)
        {
            if (!close(result.centres.view()[cell][component], reference.centres[cell][component]))
                throw std::runtime_error("Reference geometry differs from lidDrivenCavity.hpp; regenerate the forward reference");
            const T error = (result.velocity.view()[cell][component]
                             - reference.velocity[cell][component]) / options.velocityScale;
            velocityLoss += error * error;
        }
        const T error = (result.pressure.view()[cell] - reference.pressure[cell]) / options.pressureScale;
        pressureLoss += options.pressureWeight * error * error;
    }
    const scalar denominator = scalar(2) * static_cast<scalar>(reference.pressure.size());
    velocityLoss /= denominator;
    pressureLoss /= denominator;
    cavityExample::detail::requireFinite(velocityLoss);
    cavityExample::detail::requireFinite(pressureLoss);
    return {velocityLoss, pressureLoss};
}

template<typename T>
cavityExample::Result<T> forward(const Options& options, const Reference& reference,
                                  T lidSpeed, const char* label)
{
    if (options.cooldownMs)
    {
        std::cout << "Cooling for " << options.cooldownMs << " ms before " << label << std::endl;
        std::this_thread::sleep_for(std::chrono::milliseconds(options.cooldownMs));
    }
    return cavityExample::simulate<T>(reference.config, T(reference.viscosity), lidSpeed,
        [&](const cavityExample::StepInfo& info)
        {
            const int reportEvery = std::max(1, reference.config.steps / 4);
            if (info.step % reportEvery == 0 || info.step == reference.config.steps)
                std::cout << "  " << label << ": step=" << info.step << ", time=" << info.time
                          << ", max|div(phi)|=" << info.maxDivergence << std::endl;
            if (options.stepCooldownMs && info.step % 25 == 0 && info.step < reference.config.steps)
                std::this_thread::sleep_for(std::chrono::milliseconds(options.stepCooldownMs));
        });
}

void saveFields(const Options& options, const Reference& reference,
                const cavityExample::Result<Dual>& result, int iteration, scalar lidSpeed)
{
    auto out = outputFile(options.output / indexedName("iteration_", iteration));
    out << "iteration,lid_speed,step,time,cell,i,j,x,y,z,u,v,w,p,du_d_lid,dv_d_lid,dw_d_lid,dp_d_lid,u_ref,v_ref,w_ref,p_ref\n";
    for (NeoN::localIdx cell = 0; cell < result.velocity.size(); ++cell)
    {
        const auto u = result.velocity.view()[cell];
        const auto p = result.pressure.view()[cell];
        const auto xyz = result.centres.view()[cell];
        const auto target = reference.velocity[cell];
        out << iteration << ',' << lidSpeed << ',' << result.finalStep.step << ',' << result.finalStep.time
            << ',' << cell << ',' << cell % reference.config.nx << ',' << cell / reference.config.nx
            << ',' << xyz[0] << ',' << xyz[1] << ',' << xyz[2]
            << ',' << u[0].value() << ',' << u[1].value() << ',' << u[2].value() << ',' << p.value()
            << ',' << u[0].deriv(0) << ',' << u[1].deriv(0) << ',' << u[2].deriv(0) << ',' << p.deriv(0)
            << ',' << target[0] << ',' << target[1] << ',' << target[2] << ',' << reference.pressure[cell] << '\n';
    }
    out.close();
}

void checkGradient(const Options& options, const Reference& reference, scalar speed,
                   const cavityExample::Result<Dual>& active, const Dual& objective)
{
    const scalar h = scalar(1e-4) * std::max(scalar(1), std::abs(speed));
    const auto plus = forward(options, reference, speed + h, "FD plus");
    const auto minus = forward(options, reference, speed - h, "FD minus");
    const scalar fd = (loss(options, reference, plus).total()
                       - loss(options, reference, minus).total()) / (2 * h);
    const auto normalizedError = [](scalar ad, scalar finiteDifference)
    { return std::abs(ad - finiteDifference) / (1 + std::max(std::abs(ad), std::abs(finiteDifference))); };
    scalar fieldError = 0;
    for (NeoN::localIdx cell = 0; cell < active.velocity.size(); ++cell)
    {
        for (size_t c = 0; c < 3; ++c)
            fieldError = std::max(fieldError, normalizedError(active.velocity.view()[cell][c].deriv(0),
                (plus.velocity.view()[cell][c] - minus.velocity.view()[cell][c]) / (2 * h)));
        fieldError = std::max(fieldError, normalizedError(active.pressure.view()[cell].deriv(0),
            (plus.pressure.view()[cell] - minus.pressure.view()[cell]) / (2 * h)));
    }
    const scalar objectiveError = normalizedError(objective.deriv(0), fd);
    auto out = outputFile(options.output / "gradient_check.csv");
    out << "lid_speed,h,AD_d_loss_d_lid,FD_d_loss_d_lid,normalized_loss_error,max_normalized_field_error\n"
        << speed << ',' << h << ',' << objective.deriv(0) << ',' << fd << ','
        << objectiveError << ',' << fieldError << '\n';
    out.close();
    if (!std::isfinite(fd) || !std::isfinite(fieldError)
        || objectiveError > scalar(1e-4) || fieldError > scalar(1e-4))
        throw std::runtime_error("Initial field/loss derivatives failed the finite-difference check");
    std::cout << "Gradient check passed: AD=" << objective.deriv(0) << ", FD=" << fd
              << ", max normalized field error=" << fieldError << std::endl;
}

int run(const Options& options, const Reference& reference)
{
    fs::create_directories(options.output);
    auto history = outputFile(options.output / "history.csv");
    history << "iteration,lid_speed,loss,velocity_loss,pressure_loss,d_loss_d_lid\n";
    scalar speed = options.initialLidSpeed;
    std::cout << "Fitting constant lid speed to " << fs::absolute(options.reference)
              << "; grid=" << reference.config.nx << 'x' << reference.config.ny
              << ", steps=" << reference.config.steps << ", dt=" << reference.config.dt
              << ", nu=" << reference.viscosity << std::endl;

    for (int iteration = 1; iteration <= options.maxIterations; ++iteration)
    {
        // Each trajectory starts from rest. Only the constant lid BC is seeded;
        // viscosity, geometry and the physical time/iteration schedule stay passive.
        const auto result = forward(options, reference, Dual(speed, 0), "active");
        const auto parts = loss(options, reference, result);
        const Dual objective = parts.total();
        cavityExample::detail::requireFinite(objective);
        saveFields(options, reference, result, iteration, speed);
        history << iteration << ',' << speed << ',' << objective.value() << ','
                << parts.velocity.value() << ',' << parts.pressure.value() << ',' << objective.deriv(0) << '\n';
        history.flush();
        std::cout << "iteration=" << iteration << ", lid=" << speed << ", loss=" << objective.value()
                  << ", dLoss/dLid=" << objective.deriv(0) << std::endl;
        if (iteration == 1 && options.checkGradient)
            checkGradient(options, reference, speed, result, objective);

        const bool converged = objective.value() <= options.lossTolerance;
        if (converged || iteration == options.maxIterations)
        {
            auto summary = outputFile(options.output / "summary.csv");
            const std::string reason = converged ? "loss_tolerance" : "max_iterations";
            summary << "iterations,lid_speed,loss,d_loss_d_lid,converged,stop_reason,final_step,final_time,initial_lid_speed,loss_tolerance,max_iterations,learning_rate,pressure_weight,velocity_scale,pressure_scale\n"
                    << iteration << ',' << speed << ',' << objective.value() << ',' << objective.deriv(0)
                    << ',' << converged << ',' << reason << ',' << result.finalStep.step << ','
                    << result.finalStep.time << ',' << options.initialLidSpeed << ',' << options.lossTolerance
                    << ',' << options.maxIterations << ',' << options.learningRate << ',' << options.pressureWeight
                    << ',' << options.velocityScale << ',' << options.pressureScale << '\n';
            summary.close();
            history.close();
            std::cout << "Stopped: " << reason << "; final fields: "
                      << fs::absolute(options.output / indexedName("iteration_", iteration)) << std::endl;
            return 0;
        }

        const scalar gradient = objective.deriv(0);
        if (gradient == 0)
            throw std::runtime_error("Zero loss gradient before reaching tolerance; no parameter update is possible");
        scalar rate = options.learningRate;
        bool accepted = false;
        for (int trial = 0; trial < options.maxBacktracks; ++trial, rate *= scalar(0.5))
        {
            const scalar candidate = speed - rate * gradient;
            if (!std::isfinite(candidate) || candidate == speed)
                throw std::runtime_error("Non-finite or ineffective parameter update; adjust learning rate/tolerance");
            const auto trialResult = forward(options, reference, candidate, "line search");
            const scalar trialLoss = loss(options, reference, trialResult).total();
            if (trialLoss <= objective.value() - scalar(1e-4) * rate * gradient * gradient
                || trialLoss <= options.lossTolerance)
            {
                speed = candidate;
                accepted = true;
                std::cout << "  accepted rate=" << rate << ", candidate loss=" << trialLoss << std::endl;
                break;
            }
            std::cout << "  rejected rate=" << rate << ", candidate loss=" << trialLoss << std::endl;
        }
        if (!accepted) throw std::runtime_error("Gradient-descent backtracking limit reached");
    }
    throw std::logic_error("Unreachable optimization state");
}
} // namespace

int main(int argc, char** argv)
{
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--help")
        {
            std::cout << "Usage: cavityDual [--reference results/forwardSim] [--output results/dualSim]\n"
                         "  [--initial-lid-speed 0.5] [--learning-rate 1] [--loss-tolerance 1e-8]\n"
                         "  [--max-iterations 30] [--cooldown-ms 2000] [--step-cooldown-ms 500]\n"
                         "  [--pressure-weight 1] [--check-gradient]\n"
                         "The final reference step and simulation settings come from summary.csv.\n";
            return 0;
        }
    try
    {
        const Options options = parse(argc, argv);
        const Reference reference = readReference(options.reference);
        NeoN::initialize(argc, argv);
        int status = 1;
        try { status = run(options, reference); }
        catch (const std::exception& error) { std::cerr << "cavityDual: " << error.what() << '\n'; }
        NeoN::finalize();
        return status;
    }
    catch (const std::exception& error)
    {
        std::cerr << "cavityDual: " << error.what() << '\n';
        return 1;
    }
}
