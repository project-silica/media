use std::env;
use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::Command;

fn run(cmd: &mut Command, label: &str) {
    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("{label}: failed to spawn: {e}"));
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

fn locate_silica_sysroot(arch: &str) -> PathBuf {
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
    let default = manifest_dir.join(format!("../../../target/sysroot-{arch}-unknown-silica"));
    assert!(
        default.join("include").is_dir(),
        "Silica sysroot missing at {}; build mlibc sysroot or set SILICA_SYSROOT",
        default.display()
    );
    default
}

fn locate_silica_tool(env_key: &str, name: &str) -> String {
    if let Ok(p) = env::var(env_key) {
        return p;
    }
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let cand = manifest_dir
        .join("../../../target/llvm-silica/bin")
        .join(name);
    if cand.is_file() {
        return cand.display().to_string();
    }
    name.to_string()
}

/// Stage an out-of-tree source view of `third_party/libvpx` with native
/// `x86_64-silica-gcc` and `arm64-silica-gcc` platform recognition added to
/// `configure` and `build/make/configure.sh` (keeping upstream submodule clean).
fn stage_libvpx_src(src_dir: &Path, staged: &Path) {
    if staged.exists() {
        let _ = fs::remove_dir_all(staged);
    }
    fs::create_dir_all(staged).unwrap();

    for entry in fs::read_dir(src_dir).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        let dst = staged.join(&name);
        if name_str == ".git" {
            continue;
        }
        if name_str == "configure" {
            let mut text = fs::read_to_string(entry.path()).unwrap();
            let marker = "all_platforms=\"${all_platforms} x86_64-win64-vs17\"";
            assert!(text.contains(marker), "unexpected libvpx configure layout");
            text = text.replace(
                marker,
                &format!(
                    "{marker}\nall_platforms=\"${{all_platforms}} x86_64-silica-gcc\"\nall_platforms=\"${{all_platforms}} arm64-silica-gcc\""
                ),
            );
            fs::write(&dst, text).unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&dst, fs::Permissions::from_mode(0o755)).unwrap();
            }
        } else if name_str == "build" {
            fs::create_dir_all(dst.join("make")).unwrap();
            for b_entry in fs::read_dir(entry.path()).unwrap() {
                let b_entry = b_entry.unwrap();
                let b_name = b_entry.file_name();
                if b_name == "make" {
                    for m_entry in fs::read_dir(b_entry.path()).unwrap() {
                        let m_entry = m_entry.unwrap();
                        let m_name = m_entry.file_name();
                        let m_dst = dst.join("make").join(&m_name);
                        if m_name == "configure.sh" {
                            let mut text = fs::read_to_string(m_entry.path()).unwrap();
                            // Register `silica` alongside ELF64/pthreads targets for NASM/YASM and C flags.
                            text = text.replace(
                                "linux*|solaris*|android*)",
                                "linux*|solaris*|android*|silica*)",
                            );
                            text = text.replace(
                                "*-solaris-*)",
                                "*-silica-*)\n      enable_feature pthread_h\n      ;;\n    *-solaris-*)",
                            );
                            fs::write(&m_dst, text).unwrap();
                        } else {
                            symlink(m_entry.path(), m_dst).unwrap();
                        }
                    }
                } else {
                    symlink(b_entry.path(), dst.join(&b_name)).unwrap();
                }
            }
        } else {
            symlink(entry.path(), dst).unwrap();
        }
    }
}

fn main() {
    println!("cargo:rerun-if-env-changed=SILICA_LIBVPX_SRC");
    println!("cargo:rerun-if-env-changed=SILICA_SYSROOT");
    println!("cargo:rerun-if-env-changed=SILICA_CC");
    println!("cargo:rerun-if-env-changed=CFLAGS_x86_64_unknown_silica");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let target = env::var("TARGET").unwrap();
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let is_silica = target.contains("silica");

    let src_dir = locate_libvpx_src();
    let build_dir = out_dir.join("libvpx-build");
    fs::create_dir_all(&build_dir).unwrap();
    let lib_a = build_dir.join("libvpx.a");
    let stamp = build_dir.join(".silica-vpx-v3-enc-mt-simd-limit.stamp");

    if !lib_a.exists() || !stamp.exists() {
        let _ = fs::remove_dir_all(&build_dir);
        fs::create_dir_all(&build_dir).unwrap();
        let staged_src = out_dir.join("libvpx-src");
        stage_libvpx_src(&src_dir, &staged_src);
        let jobs = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .to_string();

        let mut cfg = Command::new(staged_src.join("configure"));
        cfg.current_dir(&build_dir);
        // The largest video that is decoded (`media_ring::MAX_VIDEO_WIDTH` and
        // `MAX_VIDEO_HEIGHT`).
        cfg.arg("--size-limit=3840x2160");

        if is_silica {
            let sysroot = locate_silica_sysroot(&arch);
            let cc = locate_silica_tool("SILICA_CC", "clang");
            let cxx = locate_silica_tool("SILICA_CXX", "clang++");
            let ar = locate_silica_tool("SILICA_AR", "llvm-ar");
            let vpx_target = match arch.as_str() {
                "x86_64" => "x86_64-silica-gcc",
                "aarch64" => "arm64-silica-gcc",
                other => panic!("unsupported Silica arch for libvpx: {other}"),
            };
            let march = if arch == "x86_64" {
                "-march=x86-64-v3"
            } else {
                ""
            };
            let flags = format!(
                "--target={arch}-unknown-silica --sysroot={} {march} -O2 -fPIC",
                sysroot.display()
            );
            cfg.env("CC", &cc)
                .env("CXX", &cxx)
                .env("AR", &ar)
                .env("LD", &cc)
                .env("AS", "nasm")
                .env("CFLAGS", &flags)
                .env("CXXFLAGS", &flags)
                .env("LDFLAGS", &flags)
                .arg(format!("--target={vpx_target}"));
            if arch == "x86_64" {
                cfg.args([
                    "--as=nasm",
                    "--enable-sse2",
                    "--enable-ssse3",
                    "--enable-sse4_1",
                    "--enable-avx",
                    "--enable-avx2",
                ]);
            }
        } else {
            let cc = env::var("CC").unwrap_or_else(|_| "clang".to_string());
            let ar = env::var("AR").unwrap_or_else(|_| "llvm-ar".to_string());
            cfg.env("CC", &cc)
                .env("AR", &ar)
                .env("LD", &cc)
                .env("CFLAGS", "-O2 -fPIC");
            if arch == "x86_64" {
                cfg.arg("--as=nasm");
            }
        }

        cfg.args([
            "--enable-pic",
            "--disable-examples",
            "--disable-tools",
            "--disable-docs",
            "--disable-unit-tests",
            "--enable-vp8-decoder",
            "--enable-vp9-decoder",
            "--enable-vp8-encoder",
            "--enable-vp9-encoder",
            "--enable-vp9-highbitdepth",
            "--enable-multithread",
            "--disable-shared",
            "--enable-static",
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
        fs::write(&stamp, b"ok").unwrap();
    }

    println!("cargo:rustc-link-search=native={}", build_dir.display());
    println!("cargo:rustc-link-lib=static=vpx");
}
