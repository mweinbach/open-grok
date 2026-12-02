use std::io::Write;
use std::os::unix::net::UnixStream;
use std::time::Duration;

use tokio::io::AsyncReadExt;

use super::*;

const FRAME: &[u8] = b"Content-Length: 2\r\n\r\n{}";

#[tokio::test]
async fn bytes_arrive_while_the_writer_keeps_its_end_open() {
    let (mut writer, reader) = UnixStream::pair().expect("create a socket pair");
    let mut bytes = read_on_thread(reader).expect("spawn the reader thread");
    writer.write_all(FRAME).expect("write a frame");

    let mut frame = vec![0; FRAME.len()];
    tokio::time::timeout(Duration::from_secs(30), bytes.read_exact(&mut frame))
        .await
        .expect("the frame arrives before the writer closes")
        .expect("read the frame");

    assert_eq!(FRAME, frame.as_slice());
}

#[test]
fn forward_lines_capped_stops_on_oversized_line_without_unbounded_growth() {
    let (tx, mut rx) = mpsc::channel(8);
    // First line fits within cap (16 bytes); second line exceeds cap (32 bytes, no newline).
    let mut input = b"{\"ok\":true}\n".to_vec();
    input.extend(std::iter::repeat_n(b'a', 32));
    let reader = std::io::BufReader::with_capacity(8, std::io::Cursor::new(input));

    forward_lines_capped(reader, &tx, 16);
    drop(tx);

    assert_eq!(rx.blocking_recv(), Some(b"{\"ok\":true}\n".to_vec()));
    assert_eq!(
        rx.blocking_recv(),
        None,
        "oversized line must terminate forwarding instead of buffering unboundedly"
    );
}

#[test]
fn forward_lines_capped_accepts_line_at_exact_limit() {
    let (tx, mut rx) = mpsc::channel(8);
    let input = b"123456789012345\n"; // 16 bytes exact
    let reader = std::io::BufReader::with_capacity(4, std::io::Cursor::new(&input[..]));

    forward_lines_capped(reader, &tx, 16);
    drop(tx);

    assert_eq!(rx.blocking_recv(), Some(input.to_vec()));
    assert_eq!(rx.blocking_recv(), None);
}
