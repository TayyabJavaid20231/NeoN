# SPDX-License-Identifier: Unlicense

execute_process(COMMAND git apply --reverse --check "${PATCH_FILE}"
                RESULT_VARIABLE reverse_check_result OUTPUT_QUIET ERROR_QUIET)
if(NOT reverse_check_result EQUAL 0)
  execute_process(COMMAND git apply "${PATCH_FILE}" COMMAND_ERROR_IS_FATAL ANY)
endif()
