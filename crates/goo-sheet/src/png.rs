//! A picture as a PNG file's bytes: eight bits a colour, three colours a cell, not compressed.
//!
//! The file is the signature, a header, one block of data and an end. The data are the rows, each behind a
//! zero that says "as written", wrapped as zlib's stored blocks (which hold bytes as they are, 65,535 at
//! most in each). Every chunk carries a CRC-32 and the data an Adler-32, both worked here. A panel of a
//! megapixel is 3 MB this way; a sheet's pictures are a few hundred cells a side, and a browser reads them.

/// CRC-32 (the polynomial of PNG, zlib and Ethernet) of `bytes`, carried on from `crc` (0 to start).
pub fn crc32(crc: u32, bytes: &[u8]) -> u32 {
    let mut c = !crc;
    for &b in bytes {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 == 1 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
        }
    }
    !c
}

/// Adler-32 of `bytes`.
pub fn adler32(bytes: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    // 5,552 bytes is the most that can be added before either sum could pass 2^32
    for block in bytes.chunks(5552) {
        for &x in block {
            a += x as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc32(crc32(0, kind), data).to_be_bytes());
}

/// The PNG of a picture `width` cells wide, its cells in rows.
pub fn encode(width: usize, cells: &[[u8; 3]]) -> Vec<u8> {
    assert!(
        width > 0 && cells.len().is_multiple_of(width),
        "a picture is whole rows"
    );
    let height = cells.len() / width;
    let mut raw = Vec::with_capacity(cells.len() * 3 + height);
    for row in cells.chunks(width) {
        raw.push(0);
        for c in row {
            raw.extend_from_slice(c);
        }
    }
    let mut data = vec![0x78, 0x01];
    let blocks = raw.chunks(65535).count();
    for (n, block) in raw.chunks(65535).enumerate() {
        data.push((n + 1 == blocks) as u8);
        data.extend_from_slice(&(block.len() as u16).to_le_bytes());
        data.extend_from_slice(&(!(block.len() as u16)).to_le_bytes());
        data.extend_from_slice(block);
    }
    data.extend_from_slice(&adler32(&raw).to_be_bytes());
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    let mut header = Vec::with_capacity(13);
    header.extend_from_slice(&(width as u32).to_be_bytes());
    header.extend_from_slice(&(height as u32).to_be_bytes());
    header.extend_from_slice(&[8, 2, 0, 0, 0]); // eight bits, colour, deflate, no filter choice, not interlaced
    chunk(&mut out, b"IHDR", &header);
    chunk(&mut out, b"IDAT", &data);
    chunk(&mut out, b"IEND", &[]);
    out
}

/// A picture with each cell made `k` x `k` of the same colour: a cell stays a square at any size.
pub fn enlarged(width: usize, cells: &[[u8; 3]], k: usize) -> (usize, Vec<[u8; 3]>) {
    let mut out = Vec::with_capacity(cells.len() * k * k);
    for row in cells.chunks(width) {
        let wide: Vec<[u8; 3]> = row.iter().flat_map(|c| std::iter::repeat_n(*c, k)).collect();
        for _ in 0..k {
            out.extend_from_slice(&wide);
        }
    }
    (width * k, out)
}

/// Bytes in base 64, as a page holds a picture inside itself.
pub fn base64(bytes: &[u8]) -> String {
    const LETTERS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for three in bytes.chunks(3) {
        let n =
            (three[0] as u32) << 16 | (*three.get(1).unwrap_or(&0) as u32) << 8 | *three.get(2).unwrap_or(&0) as u32;
        for k in 0..4 {
            if k <= three.len() {
                out.push(LETTERS[(n >> (18 - 6 * k) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}
