use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn run(cmd: &mut Command, label: &str) {
    let status = cmd.status().unwrap_or_else(|e| panic!("{label}: failed to spawn: {e}"));
    if !status.success() {
        panic!("{label}: failed with {status}");
    }
}

fn locate_libvpx_src() -> PathBuf {
    if let Ok(p) = env::var("SILICA_LIBVPX_SRC") {
        let dir = PathBuf::from(p);
        assert!(
            dir.join("configure").is_file(),
            "SILICA_LIBVPX_SRC ({}) does not contain libvpx configure",
            dir.display()
        );
        return dir;
    }
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let submodule = manifest_dir.join("../../third_party/libvpx");
    assert!(
        submodule.join("configure").is_file(),
        "libvpx submodule missing at {}; run `git submodule update --init third_party/libvpx` or set SILICA_LIBVPX_SRC",
        submodule.display()
    );
    submodule
}

fn locate_silica_sysroot() -> PathBuf {
    if let Ok(p) = env::var("SILICA_SYSROOT") {
        let dir = PathBuf::from(p);
        assert!(
            dir.join("include").is_dir(),
            "SILICA_SYSROOT ({}) missing include/",
            dir.display()
        );
        return dir;
    }
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let default = manifest_dir.join("../../../target/sysroot-x86_64-silica");
    assert!(
        default.join("include").is_dir(),
        "Silica sysroot missing at {}; build mlibc sysroot or set SILICA_SYSROOT",
        default.display()
    );
    default
}

fn main() {
    println!("cargo:rerun-if-env-changed=SILICA_LIBVPX_SRC");
    println!("cargo:rerun-if-env-changed=SILICA_SYSROOT");
    println!("cargo:rerun-if-env-changed=CFLAGS_x86_64_unknown_silica");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let target = env::var("TARGET").unwrap();
    let is_silica = target.contains("silica");

    let src_dir = locate_libvpx_src();

    let build_dir = out_dir.join("libvpx-build");
    fs::create_dir_all(&build_dir).unwrap();
    let lib_a = build_dir.join("libvpx.a");

    if !lib_a.exists() {
        let jobs = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).to_string();

        let (cc, ar, extra_cflags) = if is_silica {
            let sysroot = locate_silica_sysroot();
            let sysroot = sysroot.display();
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
