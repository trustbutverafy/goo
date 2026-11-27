//! What the crate promises, as tests.

use crate::png::{adler32, base64, crc32, encode, enlarged};
use crate::{number, Chart, Plate, Series, Sheet};

#[test]
fn the_checksums_are_the_published_ones() {
    // the check values every description of these sums gives for the nine digits
    assert_eq!(crc32(0, b"123456789"), 0xcbf4_3926);
    assert_eq!(adler32(b"Wikipedia"), 0x11e6_0398);
    // and a sum carried on over two pieces is the sum of the whole
    assert_eq!(crc32(crc32(0, b"1234"), b"56789"), 0xcbf4_3926);
}

#[test]
fn base_64_pads_what_does_not_fill_three_bytes() {
    assert_eq!(base64(b""), "");
    assert_eq!(base64(b"f"), "Zg==");
    assert_eq!(base64(b"fo"), "Zm8=");
    assert_eq!(base64(b"foobar"), "Zm9vYmFy");
}

#[test]
fn a_picture_is_a_png_whose_chunks_and_rows_are_where_the_format_puts_them() {
    let cells = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [9, 9, 9], [1, 2, 3], [4, 5, 6]];
    let file = encode(3, &cells);
    assert_eq!(&file[..8], &[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);
    // the header: 13 bytes, 3 wide and 2 high, eight bits of colour
    assert_eq!(&file[8..16], &[0, 0, 0, 13, b'I', b'H', b'D', b'R']);
    assert_eq!(&file[16..29], &[0, 0, 0, 3, 0, 0, 0, 2, 8, 2, 0, 0, 0]);
    assert_eq!(&file[29..33], &crc32(0, &file[12..29]).to_be_bytes());
    // the data: zlib's two bytes, one stored block that is the last, its length and the length's complement, then
    // each row behind a zero
    let data = &file[41..];
    assert_eq!(&file[37..41], b"IDAT");
    assert_eq!(&data[..7], &[0x78, 0x01, 1, 20, 0, !20u8, 0xff]);
    assert_eq!(
        &data[7..27],
        &[0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 9, 9, 9, 1, 2, 3, 4, 5, 6]
    );
    assert_eq!(&data[27..31], &adler32(&data[7..27]).to_be_bytes());
    assert_eq!(
        &file[file.len() - 12..file.len() - 4],
        &[0, 0, 0, 0, b'I', b'E', b'N', b'D']
    );
}

#[test]
fn a_picture_longer_than_one_stored_block_is_several_and_only_the_last_says_so() {
    let cells = vec![[7u8, 8, 9]; 200 * 200]; // 120,200 bytes of rows: two blocks
    let file = encode(200, &cells);
    let data = &file[41..];
    assert_eq!(&data[2..5], &[0, 0xff, 0xff]);
    assert_eq!(
        &data[5 + 65535 + 2..5 + 65535 + 5],
        &[1, (120_200u32 - 65_535) as u8, ((120_200u32 - 65_535) >> 8) as u8]
    );
}

#[test]
fn enlarging_keeps_each_cell_a_square() {
    let (width, cells) = enlarged(2, &[[1, 1, 1], [2, 2, 2]], 3);
    assert_eq!(width, 6);
    assert_eq!(cells.len(), 18);
    assert!(cells
        .chunks(6)
        .all(|row| row == [[1, 1, 1], [1, 1, 1], [1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2]]));
}

#[test]
fn a_number_is_said_in_three_digits() {
    assert_eq!(number(0.0), "0");
    assert_eq!(number(1.0), "1");
    assert_eq!(number(0.2965), "0.296");
    assert_eq!(number(12.345), "12.3");
    assert_eq!(number(900.0), "900");
    assert_eq!(number(65536.0), "65536");
    assert_eq!(number(1.5e-7), "1.50e-7");
    assert_eq!(number(-2.0e9), "-2.00e9");
}

#[test]
fn a_sheet_holds_what_it_was_given_and_nothing_a_reader_could_take_for_markup() {
    let mut sheet = Sheet::new("A name", "when & where", "What was <found>", "In a sentence.");
    sheet.section("Pictures").plates(
        &[
            Plate::look(1, vec![[1, 2, 3]], "paint"),
            Plate::map(1, vec![[4, 5, 6]], "amounts"),
        ],
        2,
    );
    sheet
        .section("Numbers")
        .facts(&[("cells", "4".into())])
        .table(&["what", "how much"], &[vec!["water".into(), "0.5".into()]]);
    sheet.chart(&Chart {
        title: "It falls".into(),
        x: "time, s".into(),
        y: "water left".into(),
        log_x: false,
        log_y: false,
        series: vec![Series {
            name: "water".into(),
            points: vec![(0.0, 1.0), (10.0, 0.5), (20.0, 0.25)],
        }],
    });
    let page = sheet.finish(&["made here".into()]);
    assert!(page.starts_with("<title>A name</title>"));
    assert!(page.contains("What was &lt;found&gt;") && page.contains("when &amp; where"));
    assert!(page.contains("class=\"kind look\"") && page.contains("class=\"kind map\""));
    assert!(page.contains("<td class=\"n\">0.5</td>") && page.contains("<td>water</td>"));
    assert!(page.contains("<polyline class=\"line s1\"") && page.contains("water: 0.25 at 20"));
    assert_eq!(page.matches("<section>").count(), page.matches("</section>").count());
    assert_eq!(page.matches("<figure").count(), page.matches("</figure>").count());
    assert!(page.trim_end().ends_with("</div>"));
}
