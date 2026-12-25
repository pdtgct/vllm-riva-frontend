// SPDX-License-Identifier: Apache-2.0

use std::path::PathBuf;

use prost::Message as _;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR")?);
    let asr = root.join("riva/proto/riva_asr.proto");
    println!(
        "cargo:rerun-if-changed={}",
        root.join("riva/proto").display()
    );

    // `protox` compiles the definitions in-process, so the build needs no
    // `protoc` binary.
    let descriptors = protox::compile([&asr], [&root])?;
    // Server reflection serves the encoded set.
    let out_dir = PathBuf::from(std::env::var("OUT_DIR")?);
    std::fs::write(
        out_dir.join("riva_descriptor.bin"),
        descriptors.encode_to_vec(),
    )?;
    tonic_prost_build::configure()
        .build_server(true)
        .build_client(true)
        .compile_fds(descriptors)?;
    Ok(())
}
