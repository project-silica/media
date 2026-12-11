use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const LIBVPX_REPO: &str = "https://github.com/webmproject/libvpx.git";
const LIBVPX_TAG: &str = "v1.15.2";

fn run(cmd: &mut Command, label: &str) {
    let status = cmd.status().unwrap_or_else(|e| panic!("{label}: failed to spawn: {e}"));
    if !status.success() {
        panic!("{label}: failed with {status}");
    }
}

fn find_src_cache(out_dir: &Path) -> PathBuf {
    if let Ok(p) = env::var("SILICA_LIBVPX_SRC") {
        return PathBuf::from(p);
    }
    // Share source checkout across targets inside the Cargo target dir if possible.
    let mut cur = out_dir.to_path_buf();
    for _ in 0..5 {
        if cur.file_name().is_some_and(|n| n == "target") {
            return cur.join("libvpx-v1.15.2");
        }
        if !cur.pop() {
            break;
        }
    }
    out_dir.join("libvpx-src")
}

fn ensure_source(src_dir: &Path) {
    if src_dir.join("configure").exists() {
        return;
    }
    if let Some(parent) = src_dir.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    // Clone into a temporary directory then rename so parallel builds don't race.
    let tmp = src_dir.with_extension(format!("tmp-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    run(
        Command::new("git").args([
            "clone",
            "--depth",
            "1",
            "--branch",
            LIBVPX_TAG,
            LIBVPX_REPO,
            tmp.to_str().unwrap(),
        ]),
        "clone webmproject/libvpx",
    );
    if fs::rename(&tmp, src_dir).is_err() {
        let _ = fs::remove_dir_all(&tmp);
        assert!(src_dir.join("configure").exists(), "libvpx source missing after clone");
    }
}

fn main() {
    println!("cargo:rerun-if-env-changed=SILICA_LIBVPX_SRC");
    println!("cargo:rerun-if-env-changed=CFLAGS_x86_64_unknown_silica");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let target = env::var("TARGET").unwrap();
    let is_silica = target.contains("silica");

    let src_dir = find_src_cache(&out_dir);
    ensure_source(&src_dir);

    let build_dir = out_dir.join("libvpx-build");
    fs::create_dir_all(&build_dir).unwrap();
    let lib_a = build_dir.join("libvpx.a");

    if !lib_a.exists() {
        let jobs = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).to_string();

        let (cc, ar, extra_cflags) = if is_silica {
            let sysroot = env::var("SILICA_SYSROOT")
                .unwrap_or_else(|_| "/home/imma/projects/silica/target/sysroot-x86_64-silica".to_string());
            (
                "clang".to_string(),
                "llvm-ar".to_string(),
                format!(
                    "--target=x86_64-unknown-none-elf -march=x86-64-v3 -O2 -fno-pic -fno-stack-protector -ftls-model=local-exec -D__silica__=1 -D_GNU_SOURCE=1 --sysroot={sysroot} -isystem {sysroot}/include"
                ),
            )
        } else {
            (
                env::var("CC").unwrap_or_else(|_| "clang".to_string()),
                env::var("AR").unwrap_or_else(|_| "llvm-ar".to_string()),
                "-O2 -fPIC".to_string(),
            )
        };

        let mut cfg = Command::new(src_dir.join("configure"));
        cfg.current_dir(&build_dir)
            .env("CC", &cc)
            .env("AR", &ar)
            .env("LD", &cc)
            .env("CFLAGS", &extra_cflags)
            .args([
                "--target=generic-gnu",
                "--disable-examples",
                "--disable-tools",
                "--disable-docs",
                "--disable-unit-tests",
                "--disable-vp8-encoder",
                "--disable-vp9-encoder",
                "--enable-vp8-decoder",
                "--enable-vp9-decoder",
                "--disable-shared",
                "--enable-static",
                "--disable-multithread",
                "--disable-runtime-cpu-detect",
                "--disable-install-bins",
                "--disable-install-srcs",
                "--disable-install-docs",
            ]);
        run(&mut cfg, "libvpx configure");

        run(
            Command::new("make")
                .current_dir(&build_dir)
                .args(["-j", &jobs, "libvpx.a"]),
            "make libvpx.a",
        );
    }

    println!("cargo:rustc-link-search=native={}", build_dir.display());
    println!("cargo:rustc-link-lib=static=vpx");
}
