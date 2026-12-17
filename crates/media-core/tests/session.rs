//! A session driven as a player drives it: input on demand, output taken at
//! the client's pace.

use media_core::session::Session;
use media_ring::{AudioRing, BitstreamRing, PixelFmt, VideoPool};
use std::process::Command;
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::time::Duration;

fn generate(name: &str, args: &[&str]) -> Vec<u8> {
    let path = std::env::temp_dir().join(format!("media-session-{}-{name}", std::process::id()));
    let status = Command::new("ffmpeg")
        .args(["-y", "-v", "error"])
        .args(args)
        .arg(&path)
        .status()
        .expect("ffmpeg is needed for this test");
    assert!(status.success(), "ffmpeg {args:?}");
    let bytes = std::fs::read(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    bytes
}

/// Memory both ends of a ring use, aligned as a page would be.
struct Lent(Vec<u64>);

impl Lent {
    fn new(bytes: usize) -> Self {
        Self(vec![0; bytes / 8 + 8])
    }
    fn at(&self) -> *mut u8 {
        (self.0.as_ptr() as usize).next_multiple_of(64) as *mut u8
    }
    fn len(&self) -> usize {
        self.0.len() * 8 - 64
    }
}

struct Client {
    input: Vec<u8>,
    at: usize,
    /// How often the input was entered elsewhere.
    restarts: usize,
    session: Session,
    ring: BitstreamRing,
    pool: VideoPool,
    audio: AudioRing,
    woken: Receiver<()>,
    _memory: [Lent; 3],
}

#[derive(Default)]
struct Heard {
    frames: Vec<u64>,
    /// Time and length in frames of each piece of audio.
    audio: Vec<(i64, usize)>,
    loudest: i16,
}

impl Client {
    fn new(input: Vec<u8>) -> Self {
        let memory = [Lent::new(1 << 17), Lent::new(1 << 22), Lent::new(1 << 16)];
        let [r, v, a] = &memory;
        // SAFETY: the memory is this client's, which outlives the session.
        let (ring, theirs) = unsafe {
            let ring = BitstreamRing::init(r.at(), r.len()).unwrap();
            (ring, BitstreamRing::attach(r.at(), r.len()).unwrap())
        };
        let (pool, pool2) = unsafe {
            let pool = VideoPool::init(v.at(), v.len(), PixelFmt::Bgra8888).unwrap();
            (pool, VideoPool::attach(v.at(), v.len()).unwrap())
        };
        let (audio, audio2) = unsafe {
            let audio = AudioRing::init(a.at(), a.len()).unwrap();
            (audio, AudioRing::attach(a.at(), a.len()).unwrap())
        };
        ring.set_input_len(Some(input.len() as u64));
        let (tell, woken) = channel();
        let session = Session::new(
            theirs,
            pool2,
            audio2,
            PixelFmt::Bgra8888,
            (1280, 720),
            move || {
                let _ = tell.send(());
            },
        )
        .unwrap();
        session.set_playing(true);
        Self {
            input,
            at: 0,
            restarts: 0,
            session,
            ring,
            pool,
            audio,
            woken,
            _memory: memory,
        }
    }

    fn feed(&mut self) {
        if let Some((asked, offset)) = self.ring.asked() {
            self.ring.restart(asked);
            self.at = offset as usize;
            self.restarts += 1;
        }
        self.at += self.ring.write(&self.input[self.at..]);
        if self.at == self.input.len() && self.ring.asked().is_none() {
            self.ring.set_eos(true);
        }
        self.session.client_moved(false);
    }

    /// Take everything there is until `enough`, or the end.
    fn run(&mut self, enough: impl Fn(&Heard) -> bool) -> Heard {
        let mut heard = Heard::default();
        let mut pixels = Vec::new();
        let mut pcm = vec![0i16; 4096];
        loop {
            self.feed();
            let mut any = false;
            while let Some(frame) = self.pool.take_next(&mut pixels) {
                heard.frames.push(frame.pts_us);
                any = true;
            }
            loop {
                let at = self.audio.next_pts_us();
                let n = self.audio.read_stereo_i16(&mut pcm);
                if n == 0 {
                    break;
                }
                heard.audio.push((at, n));
                heard.loudest = heard
                    .loudest
                    .max(pcm[..n * 2].iter().copied().max().unwrap());
                any = true;
            }
            if enough(&heard) || !any && self.session.progress().ended {
                return heard;
            }
            if !any {
                match self.woken.recv_timeout(Duration::from_secs(20)) {
                    Ok(()) => while self.woken.try_recv().is_ok() {},
                    Err(RecvTimeoutError::Timeout) => {
                        panic!("nothing for 20 s: {:?}", self.session.progress())
                    }
                    Err(e) => panic!("{e}"),
                }
            }
        }
    }
}

fn clip(name: &str, seconds: &str, more: &[&str]) -> Vec<u8> {
    let video = format!("testsrc2=size=320x240:rate=30:duration={seconds}");
    let audio = format!("sine=frequency=440:sample_rate=48000:duration={seconds}");
    let mut args = vec!["-f", "lavfi", "-i", &video, "-f", "lavfi", "-i", &audio];
    args.extend(more);
    generate(name, &args)
}

const H264: &[&str] = &[
    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-bf", "3", "-g", "45", "-c:a", "aac",
];

fn check_whole(heard: &Heard, seconds: u64) {
    assert_eq!(heard.frames.len() as u64, seconds * 30, "every frame");
    for (i, &pts) in heard.frames.iter().enumerate() {
        let due = i as u64 * 1_000_000 / 30;
        assert!(pts.abs_diff(due) < 70_000, "frame {i} at {pts}");
    }
    assert!(heard.frames.is_sorted(), "{:?}", heard.frames);
    let frames: usize = heard.audio.iter().map(|&(_, n)| n).sum();
    assert!(
        frames.abs_diff(seconds as usize * 48_000) < 4_000,
        "{frames}"
    );
    assert!(heard.loudest > 1_000);
    let mut due = heard.audio[0].0;
    for &(at, n) in &heard.audio {
        assert!((at - due).abs() < 2_000, "audio at {at}, not {due}");
        due = at + (n as i64) * 1_000_000 / 48_000;
    }
}

#[test]
fn every_frame_and_sample_comes_once_and_in_order() {
    let mp4 = clip("whole.mp4", "4", H264);
    check_whole(&Client::new(mp4).run(|_| false), 4);
    let webm = clip(
        "whole.webm",
        "4",
        &[
            "-c:v",
            "libvpx-vp9",
            "-deadline",
            "realtime",
            "-c:a",
            "libopus",
        ],
    );
    check_whole(&Client::new(webm).run(|_| false), 4);
}

#[test]
fn an_index_at_the_end_of_a_large_file_is_reached() {
    // Noise does not compress: about 12 MB, three times the window.
    let noise = "testsrc2=size=320x240:rate=30:duration=6,noise=alls=90:allf=t";
    let mp4 = generate(
        "tail.mp4",
        &[
            "-f",
            "lavfi",
            "-i",
            noise,
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=6",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-b:v",
            "16M",
            "-minrate",
            "16M",
            "-bufsize",
            "16M",
            "-g",
            "30",
            "-c:a",
            "aac",
        ],
    );
    assert!(mp4.len() > 8 << 20, "{}", mp4.len());
    let mut client = Client::new(mp4);
    check_whole(&client.run(|_| false), 6);
    assert!((1..10).contains(&client.restarts), "{}", client.restarts);
}

#[test]
fn a_seek_shows_the_frame_at_its_target() {
    let fragments = [H264, &["-movflags", "frag_keyframe+delay_moov"]].concat();
    for (name, more) in [
        ("seek.mp4", H264),
        ("seek-fragments.mp4", &fragments),
        (
            "seek.webm",
            &[
                "-c:v",
                "libvpx-vp9",
                "-deadline",
                "realtime",
                "-g",
                "45",
                "-c:a",
                "libopus",
            ][..],
        ),
    ] {
        let mut client = Client::new(clip(name, "8", more));
        client.run(|h| h.frames.len() > 10);
        // Forward, back, to the start, near the end; some while the last is
        // still under way.
        for (target, wait) in [
            (5_000_000, true),
            (1_000_000, false),
            (6_510_000, true),
            (0, true),
            (3_333_333, false),
            (7_900_000, true),
        ] {
            client.session.seek(target);
            if !wait {
                continue;
            }
            let heard = client.run(|h| !h.frames.is_empty() && !h.audio.is_empty());
            assert!(
                !heard.frames.is_empty() && !heard.audio.is_empty(),
                "{name}: nothing at {target}: {:?}",
                client.session.progress()
            );
            let first = heard.frames[0];
            assert!(
                first <= target + 70_000 && first + 70_000 > target,
                "{name}: {first} for {target}"
            );
            let audio = heard.audio[0].0;
            assert!(
                (audio - target as i64).abs() < 30_000,
                "{name}: audio {audio} for {target}"
            );
        }
        // A file in fragments need not say how long it is.
        let length = client.session.progress().info.duration_us;
        assert!(
            length == 0 && more.contains(&"-movflags") || length.abs_diff(8_000_000) < 30_000,
            "{name}: {length}"
        );
        // And on to the end, again after it.
        let rest = client.run(|_| false);
        assert!(rest.frames.len() < 10, "{:?}", rest.frames);
        client.session.seek(0);
        check_whole(&client.run(|_| false), 8);
    }
}

#[test]
fn what_is_no_media_ends_at_once() {
    let client = &mut Client::new(
        b"<!doctype html><p>not a film, although it was said to be one</p>".repeat(40),
    );
    let heard = client.run(|_| false);
    assert!(heard.frames.is_empty() && heard.audio.is_empty());
    let progress = client.session.progress();
    assert!(progress.ended && progress.errors > 0);
}

#[test]
fn a_session_ends_while_it_waits() {
    let mp4 = clip("drop.mp4", "2", H264);
    // For input, and for room.
    let half = mp4[..mp4.len() / 2].to_vec();
    let mut client = Client::new(half);
    client.ring.set_input_len(Some(mp4.len() as u64));
    client.feed();
    drop(client);
    let mut client = Client::new(mp4);
    client.feed();
    std::thread::sleep(Duration::from_millis(100));
    drop(client);
}
