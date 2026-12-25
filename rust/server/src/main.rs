// SPDX-License-Identifier: Apache-2.0

use std::process::ExitCode;

fn main() -> ExitCode {
    vllm_cmd::run_with_models_and_frontend_extension(
        vllm_riva_server::extension::register_models,
        |_log_level| vllm_riva_server::extension::riva_extension,
    )
}
