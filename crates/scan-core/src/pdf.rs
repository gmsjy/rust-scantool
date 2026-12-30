use crate::image_io::encode_jpeg;
use crate::ocr::{OcrModel, OcrPage, PaddleOcr};
use crate::pipeline::{ScanOptions, process_image, to_gray_rgba};
use anyhow::{Context, Result};
use image::{DynamicImage, RgbaImage};
use lopdf::content::{Content, Operation};
use lopdf::{Document, Object, ObjectId, Stream, dictionary};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RasterEncoding {
    /// One JPEG encode at the given quality. Best for photos and colour pages.
    Jpeg(u8),
    /// Lossless Flate-compressed RGB. Best for line art and screenshots.
    Flate,
    /// 1-bit CCITT Group 4. Best for clean black-and-white text pages.
    G4,
}

#[derive(Clone, Debug)]
pub struct RasterPage {
    pub image: RgbaImage,
    pub dpi: f32,
    pub encoding: RasterEncoding,
}

/// One export slot: either a processed photo or a page copied from a PDF.
#[derive(Clone)]
pub enum ExportPage {
    Pdf {
        path: std::path::PathBuf,
        page_number: usize,
        rotation: i32,
    },
    Image {
        image: Arc<RgbaImage>,
        options: ScanOptions,
        encoding: RasterEncoding,
        grayscale: bool,
        /// Optional PP-OCRv6 model; when set, an invisible searchable text
        /// layer is written over the raster image.
        ocr: Option<OcrModel>,
        /// Cached OCR for the exact processed raster. Avoids repeating a slow
        /// recognition pass when exporting or re-exporting.
        ocr_page: Option<std::sync::Arc<OcrPage>>,
    },
}

/// A PDF outline entry pointing at an exported page.
#[derive(Clone, Debug, PartialEq)]
pub struct PdfBookmark {
    pub title: String,
    /// One-based page number in the final export order.
    pub page: usize,
}

/// Incrementally assemble a PDF from raster pages and existing PDF pages.
pub struct PdfAssembler {
    doc: Document,
    pages_id: ObjectId,
    page_ids: Vec<ObjectId>,
}

impl PdfAssembler {
    pub fn new() -> Self {
        let mut doc = Document::with_version("1.7");
        let pages_id = doc.new_object_id();
        Self {
            doc,
            pages_id,
            page_ids: Vec::new(),
        }
    }

    /// Append every page of a source PDF. Returns the 1-based page numbers
    /// assigned in this assembler.
    pub fn append_pdf(&mut self, path: impl AsRef<Path>) -> Result<Vec<u32>> {
        let start = self.page_ids.len() as u32 + 1;
        let mut doc = Document::load(path.as_ref())
            .with_context(|| format!("load PDF {}", path.as_ref().display()))?;
        // Reserve ids strictly above every id already used by this assembler.
        // Starting at 1 would silently overwrite `pages_id` (id 1) and corrupt
        // any source object that happens to land on the same number.
        let renumber_from = self.doc.max_id.saturating_add(1).max(1);
        doc.renumber_objects_with(renumber_from);

        let mut pages = Vec::new();
        for (_, page_id) in doc.get_pages() {
            let mut page = doc
                .get_object(page_id)
                .and_then(Object::as_dict)
                .cloned()
                .context("missing page dictionary")?;
            for key in [b"MediaBox".as_slice(), b"CropBox", b"Resources", b"Rotate"] {
                if !page.has(key)
                    && let Some(value) = inherited_attr(&doc, page_id, key)
                {
                    page.set(key, value);
                }
            }
            page.set("Parent", self.pages_id);
            pages.push((page_id, page));
        }

        self.doc.objects.extend(doc.objects);
        self.doc.max_id = self.doc.max_id.max(doc.max_id);
        let count = pages.len() as u32;
        for (page_id, page) in pages {
            self.doc.objects.insert(page_id, Object::Dictionary(page));
            self.page_ids.push(page_id);
        }
        Ok((start..start + count).collect())
    }

    pub fn append_raster(&mut self, page: &RasterPage) -> Result<u32> {
        self.append_raster_with_ocr(page, None)
    }

    pub fn append_raster_with_ocr(
        &mut self,
        page: &RasterPage,
        ocr: Option<&OcrPage>,
    ) -> Result<u32> {
        let number = self.page_ids.len() as u32 + 1;
        let img_id = add_raster_xobject(&mut self.doc, page)?;
        let page_w = page.image.width() as f32 / page.dpi.max(1.0) * 72.0;
        let page_h = page.image.height() as f32 / page.dpi.max(1.0) * 72.0;
        let name = format!("Im{number}");
        let mut xobjects = lopdf::Dictionary::new();
        xobjects.set(name.as_bytes(), img_id);
        let mut resources = lopdf::Dictionary::new();
        resources.set("XObject", Object::Dictionary(xobjects));
        let mut operations = vec![
            Operation::new("q", vec![]),
            Operation::new(
                "cm",
                vec![
                    page_w.into(),
                    0.into(),
                    0.into(),
                    page_h.into(),
                    0.into(),
                    0.into(),
                ],
            ),
            Operation::new("Do", vec![Object::Name(name.into_bytes())]),
            Operation::new("Q", vec![]),
        ];
        if let Some(ocr) = ocr.filter(|ocr| !ocr.is_empty()) {
            let font_id = add_cjk_font(&mut self.doc, ocr);
            let mut fonts = lopdf::Dictionary::new();
            fonts.set("F1", font_id);
            resources.set("Font", Object::Dictionary(fonts));
            operations.extend(text_layer_operations(
                ocr,
                page_w,
                page_h,
                72.0 / page.dpi.max(1.0),
            ));
        }
        let content = Content { operations };
        let content_id = self.doc.add_object(Stream::new(
            dictionary! {},
            content.encode().context("encode page content")?,
        ));
        let page_id = self.doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => self.pages_id,
            "MediaBox" => vec![0.into(), 0.into(), page_w.into(), page_h.into()],
            "Resources" => Object::Dictionary(resources),
            "Contents" => content_id,
        });
        self.page_ids.push(page_id);
        Ok(number)
    }

    /// Keep only `order` (1-based assembler page numbers), apply extra
    /// clockwise rotations, and write the final PDF.
    pub fn finish(
        mut self,
        order: &[u32],
        rotations: &HashMap<u32, i32>,
        output: impl AsRef<Path>,
        title: Option<&str>,
        bookmarks: &[PdfBookmark],
    ) -> Result<()> {
        let mut kids = Vec::with_capacity(order.len());
        for number in order {
            let id = self
                .page_ids
                .get(number.saturating_sub(1) as usize)
                .copied()
                .with_context(|| format!("page {number} is not in this assembler"))?;
            kids.push(id);
        }
        for (id, number) in kids.iter().zip(order) {
            if let Some(extra) = rotations.get(number).copied().filter(|r| *r != 0)
                && let Ok(dict) = self.doc.get_object_mut(*id).and_then(Object::as_dict_mut)
            {
                let current = dict.get(b"Rotate").and_then(Object::as_i64).unwrap_or(0);
                dict.set("Rotate", (current + extra as i64).rem_euclid(360));
            }
        }

        let kid_refs: Vec<Object> = kids.iter().copied().map(Object::Reference).collect();
        let pages = dictionary! {
            "Type" => "Pages",
            "Kids" => kid_refs,
            "Count" => order.len() as i64,
        };
        self.doc
            .objects
            .insert(self.pages_id, Object::Dictionary(pages));
        let mut catalog = dictionary! {
            "Type" => "Catalog",
            "Pages" => self.pages_id,
        };
        if let Some(title) = title {
            let info_id = self.doc.add_object(dictionary! {
                "Title" => Object::String(title.as_bytes().to_vec(), lopdf::StringFormat::Literal),
                "Producer" => Object::String(b"ScanTool".to_vec(), lopdf::StringFormat::Literal),
            });
            self.doc.trailer.set("Info", info_id);
        }
        if !bookmarks.is_empty() {
            let mut items: Vec<ObjectId> = Vec::new();
            for bookmark in bookmarks {
                let Some(page_id) = kids.get(bookmark.page.saturating_sub(1)).copied() else {
                    continue;
                };
                let item_id = self.doc.add_object(dictionary! {
                    "Title" => Object::String(bookmark.title.as_bytes().to_vec(), lopdf::StringFormat::Literal),
                    "Parent" => self.pages_id,
                    "Dest" => vec![page_id.into(), Object::Name(b"Fit".to_vec())],
                });
                items.push(item_id);
            }
            if !items.is_empty() {
                let outline_id = self.doc.add_object(dictionary! {
                    "Type" => "Outlines",
                    "First" => items[0],
                    "Last" => *items.last().unwrap(),
                    "Count" => items.len() as i64,
                });
                for (index, item_id) in items.iter().enumerate() {
                    if let Ok(dict) = self
                        .doc
                        .get_object_mut(*item_id)
                        .and_then(Object::as_dict_mut)
                    {
                        dict.set("Parent", outline_id);
                        if index > 0 {
                            dict.set("Prev", items[index - 1]);
                        }
                        if index + 1 < items.len() {
                            dict.set("Next", items[index + 1]);
                        }
                    }
                }
                catalog.set("Outlines", outline_id);
            }
        }
        let catalog_id = self.doc.add_object(catalog);
        self.doc.trailer.set("Root", catalog_id);
        self.doc.prune_objects();
        self.doc.compress();
        save_document(&mut self.doc, output.as_ref())?;
        Ok(())
    }
}

impl Default for PdfAssembler {
    fn default() -> Self {
        Self::new()
    }
}

/// Build a PDF from raster pages. Page size is derived from pixels and DPI.
pub fn images_to_pdf(pages: &[RasterPage], path: impl AsRef<Path>) -> Result<()> {
    let mut assembler = PdfAssembler::new();
    let mut order = Vec::with_capacity(pages.len());
    for page in pages {
        order.push(assembler.append_raster(page)?);
    }
    assembler.finish(&order, &HashMap::new(), path, None, &[])?;
    Ok(())
}

/// Build one PDF from processed photos and pages of existing PDFs, in order.
pub fn build_pdf(
    plan: Vec<ExportPage>,
    output: impl AsRef<Path>,
    title: Option<&str>,
    bookmarks: &[PdfBookmark],
) -> Result<()> {
    build_pdf_with_progress(plan, output, title, bookmarks, None, None)
}

/// Marker error returned when `cancel` was set; callers can downcast it to
/// distinguish a user cancellation from a real failure.
#[derive(Debug)]
pub struct ExportCancelled;

impl std::fmt::Display for ExportCancelled {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("export cancelled")
    }
}

impl std::error::Error for ExportCancelled {}

/// Like [`build_pdf`], reporting finished pages into `progress` and stopping
/// between pages when `cancel` is set (architecture review M3). The output
/// file is only written after all pages succeed, so cancelling leaves no
/// partial PDF behind.
pub fn build_pdf_with_progress(
    plan: Vec<ExportPage>,
    output: impl AsRef<Path>,
    title: Option<&str>,
    bookmarks: &[PdfBookmark],
    progress: Option<&AtomicUsize>,
    cancel: Option<&AtomicBool>,
) -> Result<()> {
    let mut assembler = PdfAssembler::new();
    let mut order = Vec::new();
    let mut rotations = HashMap::new();
    let mut pdf_cache: HashMap<std::path::PathBuf, Vec<u32>> = HashMap::new();

    for (index, page) in plan.into_iter().enumerate() {
        if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            return Err(ExportCancelled.into());
        }
        match page {
            ExportPage::Pdf {
                path,
                page_number,
                rotation,
            } => {
                if !pdf_cache.contains_key(&path) {
                    let numbers = assembler.append_pdf(&path)?;
                    pdf_cache.insert(path.clone(), numbers);
                }
                let numbers = pdf_cache.get(&path).context("PDF cache missing")?;
                let number = *numbers
                    .get(page_number.saturating_sub(1))
                    .with_context(|| {
                        format!("page {page_number} out of range in {}", path.display())
                    })?;
                order.push(number);
                if rotation != 0 {
                    rotations.insert(number, rotation);
                }
            }
            ExportPage::Image {
                image,
                options,
                encoding,
                grayscale,
                ocr,
                ocr_page,
            } => {
                let result = process_image(&image, &options)?;
                let dpi_out = result.output_dpi;
                let image = if grayscale {
                    to_gray_rgba(&result.image)
                } else {
                    result.image
                };
                // Page fitting (physical size, fit mode and manual padding)
                // is already the final stage of `process_image`.
                let ocr_page = if let Some(cached) = ocr_page {
                    Some((*cached).clone())
                } else if let Some(model) = ocr {
                    Some(PaddleOcr::recognize_shared(model, &image)?)
                } else {
                    None
                };
                let number = assembler.append_raster_with_ocr(
                    &RasterPage {
                        image,
                        dpi: dpi_out,
                        encoding,
                    },
                    ocr_page.as_ref(),
                )?;
                order.push(number);
            }
        }
        if let Some(progress) = progress {
            progress.store(index + 1, Ordering::Relaxed);
        }
    }
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return Err(ExportCancelled.into());
    }
    assembler.finish(&order, &rotations, output, title, bookmarks)
}

fn add_raster_xobject(doc: &mut Document, page: &RasterPage) -> Result<ObjectId> {
    let (w, h) = page.image.dimensions();
    match page.encoding {
        RasterEncoding::Jpeg(quality) => {
            let jpeg = encode_jpeg(&page.image, quality)?;
            let id = doc.add_object(Stream::new(
                dictionary! {
                    "Type" => "XObject",
                    "Subtype" => "Image",
                    "Width" => w as i64,
                    "Height" => h as i64,
                    "ColorSpace" => "DeviceRGB",
                    "BitsPerComponent" => 8,
                    "Filter" => "DCTDecode",
                },
                jpeg,
            ));
            Ok(id)
        }
        RasterEncoding::Flate => {
            let rgb = DynamicImage::ImageRgba8(page.image.clone()).into_rgb8();
            let mut encoder =
                flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::new(6));
            encoder.write_all(rgb.as_raw())?;
            let compressed = encoder.finish()?;
            let id = doc.add_object(Stream::new(
                dictionary! {
                    "Type" => "XObject",
                    "Subtype" => "Image",
                    "Width" => w as i64,
                    "Height" => h as i64,
                    "ColorSpace" => "DeviceRGB",
                    "BitsPerComponent" => 8,
                    "Filter" => "FlateDecode",
                },
                compressed,
            ));
            Ok(id)
        }
        RasterEncoding::G4 => {
            if w > u16::MAX as u32 || h > u32::MAX {
                anyhow::bail!("page too large for CCITT G4 encoding: {w}x{h}");
            }
            let bits = encode_g4(&page.image)?;
            let id = doc.add_object(Stream::new(
                dictionary! {
                    "Type" => "XObject",
                    "Subtype" => "Image",
                    "Width" => w as i64,
                    "Height" => h as i64,
                    "ColorSpace" => "DeviceGray",
                    "BitsPerComponent" => 1,
                    "Filter" => "CCITTFaxDecode",
                    "DecodeParms" => dictionary! {
                        "K" => -1,
                        "Columns" => w as i64,
                        "Rows" => h as i64,
                        "BlackIs1" => true,
                    },
                },
                bits,
            ));
            Ok(id)
        }
    }
}

/// Binarize a page with a local mean threshold, then encode as CCITT G4.
/// Uses inverted polarity (black = 1) to match the PDF `BlackIs1` flag.
fn encode_g4(image: &RgbaImage) -> Result<Vec<u8>> {
    let (w, h) = image.dimensions();
    let gray: image::GrayImage = image::DynamicImage::ImageRgba8(image.clone()).to_luma8();
    let blurred = imageproc::filter::gaussian_blur_f32(&gray, 8.0);
    let writer = fax::VecWriter::new();
    let mut encoder = fax::encoder::Encoder::new(writer);
    for y in 0..h {
        let mut line = Vec::with_capacity(w as usize);
        for x in 0..w {
            let value = gray.get_pixel(x, y)[0] as f32;
            let local = blurred.get_pixel(x, y)[0] as f32;
            let threshold = (local * 0.88).clamp(90.0, 210.0);
            line.push(if value < threshold {
                fax::Color::Black
            } else {
                fax::Color::White
            });
        }
        encoder
            .encode_line(line.into_iter(), w as u16)
            .context("encode CCITT G4 line")?;
    }
    Ok(encoder.finish().context("finish CCITT G4")?.finish())
}

/// Build a Type0 CJK font that uses the viewer's standard STSong/GB1
/// substitute, plus a ToUnicode map so search and copy work without embedding
/// a multi-megabyte font.
fn add_cjk_font(doc: &mut Document, ocr: &OcrPage) -> ObjectId {
    let to_unicode = build_to_unicode_cmap(ocr);
    let to_unicode_id = doc.add_object(Stream::new(dictionary! {}, to_unicode));
    let descriptor_id = doc.add_object(dictionary! {
        "Type" => "FontDescriptor",
        "FontName" => Object::Name(b"STSong-Light".to_vec()),
        "Flags" => 4,
        "FontBBox" => vec![0.into(), (-200).into(), 1000.into(), 900.into()],
        "ItalicAngle" => 0,
        "Ascent" => 880,
        "Descent" => -120,
        "CapHeight" => 700,
        "StemV" => 80,
    });
    let cid_font = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "CIDFontType0",
        "BaseFont" => Object::Name(b"STSong-Light".to_vec()),
        "CIDSystemInfo" => dictionary! {
            "Registry" => Object::String(b"Adobe".to_vec(), lopdf::StringFormat::Literal),
            "Ordering" => Object::String(b"GB1".to_vec(), lopdf::StringFormat::Literal),
            "Supplement" => 4,
        },
        "FontDescriptor" => Object::Reference(descriptor_id),
        "DW" => 1000,
    });
    doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type0",
        "BaseFont" => Object::Name(b"STSong-Light".to_vec()),
        "Encoding" => Object::Name(b"UniGB-UCS2-H".to_vec()),
        "DescendantFonts" => vec![Object::Reference(cid_font)],
        "ToUnicode" => Object::Reference(to_unicode_id),
    })
}

fn build_to_unicode_cmap(ocr: &OcrPage) -> Vec<u8> {
    let mut units: Vec<u16> = ocr
        .words
        .iter()
        .flat_map(|word| word.text.encode_utf16())
        .filter(|unit| *unit != 0)
        .collect();
    units.sort_unstable();
    units.dedup();
    let mut cmap = String::new();
    cmap.push_str(
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
         /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
         /CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n\
         1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n",
    );
    for chunk in units.chunks(100) {
        cmap.push_str(&format!("{} beginbfchar\n", chunk.len()));
        for unit in chunk {
            cmap.push_str(&format!("<{unit:04X}> <{unit:04X}>\n"));
        }
        cmap.push_str("endbfchar\n");
    }
    cmap.push_str("endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n");
    cmap.into_bytes()
}

fn text_layer_operations(
    ocr: &OcrPage,
    page_w: f32,
    page_h: f32,
    pixel_to_point: f32,
) -> Vec<Operation> {
    let mut operations = vec![
        Operation::new("BT", vec![]),
        Operation::new("Tr", vec![3.into()]),
    ];
    for word in &ocr.words {
        let (x0, y0, _x1, y1) = word_bounds(&word.quad);
        let height = (y1 - y0).max(1.0) * pixel_to_point;
        let font_size = (height * 0.82).clamp(4.0, 72.0);
        let x = (x0 * pixel_to_point).clamp(0.0, page_w.max(0.0));
        let baseline = (page_h - y1 * pixel_to_point + height * 0.12).clamp(0.0, page_h.max(0.0));
        operations.push(Operation::new(
            "Tf",
            vec![Object::Name(b"F1".to_vec()), font_size.into()],
        ));
        operations.push(Operation::new(
            "Tm",
            vec![
                1.into(),
                0.into(),
                0.into(),
                1.into(),
                x.into(),
                baseline.into(),
            ],
        ));
        let utf16: Vec<u8> = word
            .text
            .encode_utf16()
            .flat_map(|unit| unit.to_be_bytes())
            .collect();
        operations.push(Operation::new(
            "Tj",
            vec![Object::String(utf16, lopdf::StringFormat::Hexadecimal)],
        ));
    }
    operations.push(Operation::new("Tr", vec![0.into()]));
    operations.push(Operation::new("ET", vec![]));
    operations
}

fn word_bounds(quad: &crate::geom::Quad) -> (f32, f32, f32, f32) {
    let x0 = quad.points.iter().map(|p| p.x).fold(f32::MAX, f32::min);
    let y0 = quad.points.iter().map(|p| p.y).fold(f32::MAX, f32::min);
    let x1 = quad.points.iter().map(|p| p.x).fold(f32::MIN, f32::max);
    let y1 = quad.points.iter().map(|p| p.y).fold(f32::MIN, f32::max);
    (x0, y0, x1, y1)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PdfPageInfo {
    pub number: u32,
    pub width_pt: f32,
    pub height_pt: f32,
    pub rotation: i32,
}

pub fn inspect_pdf(path: impl AsRef<Path>) -> Result<Vec<PdfPageInfo>> {
    let doc = Document::load(path.as_ref())
        .with_context(|| format!("load PDF {}", path.as_ref().display()))?;
    let mut out = Vec::new();
    for (number, id) in doc.get_pages() {
        let (w, h) = page_size(&doc, id).unwrap_or((595.0, 842.0));
        let rotation = inherited_attr(&doc, id, b"Rotate")
            .and_then(|o| o.as_i64().ok())
            .unwrap_or(0) as i32;
        out.push(PdfPageInfo {
            number,
            width_pt: w,
            height_pt: h,
            rotation,
        });
    }
    Ok(out)
}

/// Heuristic: a PDF page is a scanned raster when it contains a single large
/// image and almost no text operators. Such pages benefit from the photo
/// pipeline; text/vector PDF pages should stay as native PDF pages.
pub fn is_scanned_pdf_page(path: impl AsRef<Path>, page_number: usize) -> bool {
    let Ok(doc) = Document::load(path.as_ref()) else {
        return false;
    };
    let Some(page_id) = doc.get_pages().get(&(page_number as u32)).copied() else {
        return false;
    };
    let Ok(content_id) = doc.get_dictionary(page_id).and_then(|d| d.get(b"Contents")) else {
        return false;
    };
    let content = match content_id {
        Object::Reference(id) => doc
            .get_object(*id)
            .ok()
            .and_then(|obj| obj.as_stream().ok())
            .and_then(|stream| stream.decompressed_content().ok()),
        Object::Stream(stream) => stream.decompressed_content().ok(),
        _ => None,
    }
    .unwrap_or_default();
    let ops = Content::decode(&content)
        .map(|c| c.operations)
        .unwrap_or_default();
    let has_text = ops
        .iter()
        .any(|op| matches!(op.operator.as_str(), "Tj" | "TJ" | "'" | "\""));
    if has_text {
        return false;
    }
    let images = doc
        .get_dictionary(page_id)
        .ok()
        .and_then(|d| inherited_attr_from_dict(&doc, d, b"Resources"))
        .and_then(|res| res.as_dict().ok())
        .and_then(|res| res.get_deref(b"XObject", &doc).ok())
        .and_then(|xobj| xobj.as_dict().ok())
        .map(|xobj| {
            xobj.iter()
                .filter(|(_, obj)| {
                    let obj = match obj.as_reference().ok() {
                        Some(id) => doc.get_object(id).ok(),
                        None => Some(*obj),
                    };
                    obj.and_then(|obj| obj.as_stream().ok())
                        .and_then(|stream| stream.dict.get(b"Subtype").ok())
                        .and_then(|subtype| subtype.as_name().ok())
                        == Some(b"Image")
                })
                .count()
        })
        .unwrap_or(0);
    images > 0
}

fn inherited_attr_from_dict<'a>(
    doc: &'a Document,
    dict: &'a lopdf::Dictionary,
    key: &[u8],
) -> Option<&'a Object> {
    if let Ok(value) = dict.get(key) {
        return Some(value);
    }
    let parent = dict.get(b"Parent").ok()?.as_reference().ok()?;
    let parent = doc.get_object(parent).ok()?.as_dict().ok()?;
    inherited_attr_from_dict(doc, parent, key)
}

/// Merge PDFs in order. Pages are flattened into a single page tree.
pub fn merge_pdfs(inputs: &[impl AsRef<Path>], output: impl AsRef<Path>) -> Result<()> {
    let mut assembler = PdfAssembler::new();
    let mut order = Vec::new();
    for input in inputs {
        order.extend(assembler.append_pdf(input)?);
    }
    assembler.finish(&order, &HashMap::new(), output, None, &[])
}

/// Apply a new page order (1-based source page numbers).
pub fn reorder_pages(
    path: impl AsRef<Path>,
    order: &[u32],
    output: impl AsRef<Path>,
) -> Result<()> {
    let mut doc = Document::load(path.as_ref())?;
    let pages = doc.get_pages();
    let kids = order
        .iter()
        .filter_map(|n| pages.get(n).copied())
        .map(Object::Reference)
        .collect::<Vec<_>>();
    let root = doc.catalog()?.get(b"Pages")?.as_reference()?;
    let pages_dict = doc.get_object_mut(root)?.as_dict_mut()?;
    pages_dict.set("Kids", kids);
    pages_dict.set("Count", order.len() as i64);
    doc.prune_objects();
    doc.save(output)?;
    Ok(())
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct OptimizeReport {
    pub before_bytes: u64,
    pub after_bytes: u64,
    pub images_reencoded: usize,
    pub images_skipped: usize,
}

/// Recompress JPEG/raw RGB image XObjects, downsampling above `target_dpi`.
pub fn optimize_pdf(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    target_dpi: f32,
    quality: u8,
) -> Result<OptimizeReport> {
    let input = input.as_ref();
    let output = output.as_ref();
    if same_path(input, output) {
        anyhow::bail!("输出路径不能与原 PDF 相同，请另存为新文件");
    }
    let before = std::fs::metadata(input).map(|m| m.len()).unwrap_or(0);
    let mut doc = Document::load(input)?;
    let dpi_map = image_dpi_map(&doc);
    let mut report = OptimizeReport {
        before_bytes: before,
        ..Default::default()
    };

    let ids: Vec<ObjectId> = doc.objects.keys().copied().collect();
    for id in ids {
        let Some(stream) = doc
            .objects
            .get_mut(&id)
            .and_then(|o| o.as_stream_mut().ok())
        else {
            continue;
        };
        let is_image = stream
            .dict
            .get(b"Subtype")
            .and_then(Object::as_name)
            .map(|n| n == b"Image")
            .unwrap_or(false);
        if !is_image || stream.dict.has(b"SMask") {
            continue;
        }
        if stream
            .dict
            .get(b"ImageMask")
            .and_then(Object::as_bool)
            .unwrap_or(false)
            || stream.dict.has(b"Decode")
        {
            report.images_skipped += 1;
            continue;
        }
        let bits = stream
            .dict
            .get(b"BitsPerComponent")
            .and_then(Object::as_i64)
            .unwrap_or(8);
        // Only 8-bit DeviceRGB/DeviceGray can be decoded and re-encoded
        // without interpreting ICC profiles or indexed palettes ourselves.
        let color_space = match stream.dict.get(b"ColorSpace") {
            Ok(Object::Name(name)) if name == b"DeviceRGB" || name == b"DeviceGray" => name.clone(),
            _ => {
                report.images_skipped += 1;
                continue;
            }
        };
        if bits != 8 {
            report.images_skipped += 1;
            continue;
        }
        let filters = stream.filters().unwrap_or_default();
        let filter = filters.first().map(|f| *f);
        let Some(filter) = filter else {
            continue;
        };
        if filters.len() != 1 {
            report.images_skipped += 1;
            continue;
        }
        if filter != b"DCTDecode" && filter != b"FlateDecode" {
            report.images_skipped += 1;
            continue;
        }
        if filter == b"FlateDecode" && stream.dict.has(b"DecodeParms") {
            report.images_skipped += 1;
            continue;
        }

        let bytes = if filter == b"DCTDecode" {
            stream.content.clone()
        } else {
            match stream.decompressed_content_with_limit(512 * 1024 * 1024) {
                Ok(v) => v,
                Err(_) => {
                    report.images_skipped += 1;
                    continue;
                }
            }
        };
        let width = stream
            .dict
            .get(b"Width")
            .and_then(Object::as_i64)
            .unwrap_or(0) as u32;
        let height = stream
            .dict
            .get(b"Height")
            .and_then(Object::as_i64)
            .unwrap_or(0) as u32;
        let Some(img) = decode_image_object(&bytes, filter, width, height, &color_space) else {
            report.images_skipped += 1;
            continue;
        };
        let (mut w, mut h) = img.dimensions();
        let dpi = dpi_map.get(&id).copied().unwrap_or(target_dpi);
        if dpi > target_dpi * 1.05 && dpi > 0.0 {
            let scale = target_dpi / dpi;
            let nw = ((w as f32 * scale).round() as u32).max(8);
            let nh = ((h as f32 * scale).round() as u32).max(8);
            if nw < w || nh < h {
                let resized =
                    image::imageops::resize(&img, nw, nh, image::imageops::FilterType::Lanczos3);
                w = nw;
                h = nh;
                let jpeg = encode_jpeg(&resized, quality)?;
                replace_image_stream(stream, jpeg, w, h, b"DeviceRGB");
                report.images_reencoded += 1;
                continue;
            }
        }
        let jpeg = encode_jpeg(&img, quality)?;
        if jpeg.len() + 64 < stream.content.len() || filter == b"FlateDecode" {
            replace_image_stream(stream, jpeg, w, h, b"DeviceRGB");
            report.images_reencoded += 1;
        } else {
            report.images_skipped += 1;
        }
    }

    doc.prune_objects();
    doc.compress();
    save_document(&mut doc, output)?;
    report.after_bytes = std::fs::metadata(output).map(|m| m.len()).unwrap_or(0);

    // Never keep a recompressed PDF that grew significantly.
    if report.after_bytes > report.before_bytes && before > 0 {
        std::fs::copy(input, output)?;
        report.after_bytes = before;
    }
    Ok(report)
}

/// Write next to the destination and swap in one step, so a failed or
/// interrupted save can never leave a truncated PDF in place of a good one.
fn save_document(doc: &mut Document, output: &Path) -> Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SAVE_SEQ: AtomicU64 = AtomicU64::new(0);

    let mut tmp = output.as_os_str().to_owned();
    let seq = SAVE_SEQ.fetch_add(1, Ordering::Relaxed);
    tmp.push(format!(".{}.{seq}.part", std::process::id()));
    let tmp = std::path::PathBuf::from(tmp);
    if let Err(error) = doc.save(&tmp) {
        let _ = std::fs::remove_file(&tmp);
        return Err(error).with_context(|| format!("write {}", output.display()));
    }
    if let Err(error) = std::fs::rename(&tmp, output) {
        let _ = std::fs::remove_file(&tmp);
        return Err(error).with_context(|| format!("replace {}", output.display()));
    }
    Ok(())
}

fn same_path(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

fn decode_image_object(
    bytes: &[u8],
    filter: &[u8],
    width: u32,
    height: u32,
    color_space: &[u8],
) -> Option<RgbaImage> {
    if filter == b"DCTDecode" {
        image::load_from_memory_with_format(bytes, image::ImageFormat::Jpeg)
            .ok()
            .map(|i| i.into_rgba8())
    } else if width == 0 || height == 0 {
        None
    } else if color_space == b"DeviceGray" {
        let need = (width * height) as usize;
        if bytes.len() < need {
            return None;
        }
        let gray = image::GrayImage::from_raw(width, height, bytes[..need].to_vec())?;
        Some(image::DynamicImage::ImageLuma8(gray).into_rgba8())
    } else {
        let need = (width * height * 3) as usize;
        if bytes.len() < need {
            return None;
        }
        let rgb = image::RgbImage::from_raw(width, height, bytes[..need].to_vec())?;
        Some(image::DynamicImage::ImageRgb8(rgb).into_rgba8())
    }
}

fn replace_image_stream(
    stream: &mut Stream,
    content: Vec<u8>,
    width: u32,
    height: u32,
    color_space: &[u8],
) {
    stream.set_content(content);
    stream.dict.set("Width", width as i64);
    stream.dict.set("Height", height as i64);
    stream
        .dict
        .set("ColorSpace", Object::Name(color_space.to_vec()));
    stream.dict.set("BitsPerComponent", 8i64);
    stream
        .dict
        .set("Filter", Object::Name(b"DCTDecode".to_vec()));
    stream.dict.remove(b"DecodeParms");
}

fn image_dpi_map(doc: &Document) -> HashMap<ObjectId, f32> {
    let mut map = HashMap::new();
    for (_, page_id) in doc.get_pages() {
        let (page_w, _) = page_size(doc, page_id).unwrap_or((595.0, 842.0));
        let Some(resources) = inherited_attr(doc, page_id, b"Resources") else {
            continue;
        };
        let Ok(resources) = resources.as_dict() else {
            continue;
        };
        let Ok(xobjects) = resources.get_deref(b"XObject", doc) else {
            continue;
        };
        let Ok(xobjects) = xobjects.as_dict() else {
            continue;
        };
        for (_, value) in xobjects.iter() {
            let Some(id) = value.as_reference().ok() else {
                continue;
            };
            let Some(stream) = doc.get_object(id).ok().and_then(|o| o.as_stream().ok()) else {
                continue;
            };
            if stream
                .dict
                .get(b"Subtype")
                .and_then(Object::as_name)
                .map(|n| n != b"Image")
                .unwrap_or(true)
            {
                continue;
            }
            let Ok(w) = stream.dict.get(b"Width").and_then(Object::as_i64) else {
                continue;
            };
            let dpi = w as f32 / (page_w / 72.0).max(0.1);
            map.entry(id)
                .and_modify(|v: &mut f32| *v = v.max(dpi))
                .or_insert(dpi);
        }
    }
    map
}

fn page_size(doc: &Document, page_id: ObjectId) -> Option<(f32, f32)> {
    let obj = inherited_attr(doc, page_id, b"MediaBox")?;
    let arr = obj.as_array().ok()?;
    if arr.len() != 4 {
        return None;
    }
    let nums: Vec<f32> = arr
        .iter()
        .filter_map(|o| {
            o.as_float()
                .ok()
                .or_else(|| o.as_i64().ok().map(|v| v as f32))
        })
        .collect();
    if nums.len() != 4 {
        return None;
    }
    Some(((nums[2] - nums[0]).abs(), (nums[3] - nums[1]).abs()))
}

fn inherited_attr(doc: &Document, mut id: ObjectId, key: &[u8]) -> Option<Object> {
    for _ in 0..16 {
        let dict = doc.get_object(id).ok()?.as_dict().ok()?;
        if let Ok(value) = dict.get(key) {
            return value
                .as_reference()
                .ok()
                .and_then(|r| doc.get_object(r).ok())
                .cloned()
                .or_else(|| Some(value.clone()));
        }
        let parent = dict.get(b"Parent").ok()?.as_reference().ok()?;
        id = parent;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    #[test]
    fn writes_and_reads_raster_pdf() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("out.pdf");
        let img = RgbaImage::from_pixel(300, 400, Rgba([240, 240, 240, 255]));
        images_to_pdf(
            &[RasterPage {
                image: img,
                dpi: 300.0,
                encoding: RasterEncoding::Jpeg(90),
            }],
            &path,
        )
        .unwrap();
        let info = inspect_pdf(&path).unwrap();
        assert_eq!(info.len(), 1);
        assert!((info[0].width_pt - 72.0).abs() < 0.5);
        assert!((info[0].height_pt - 96.0).abs() < 0.5);
    }

    #[test]
    fn writes_g4_pdf() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("g4.pdf");
        let mut img = RgbaImage::from_pixel(300, 400, Rgba([245, 245, 245, 255]));
        for y in 40..360 {
            for x in 30..270 {
                if y % 40 < 4 {
                    img.put_pixel(x, y, Rgba([25, 25, 25, 255]));
                }
            }
        }
        images_to_pdf(
            &[RasterPage {
                image: img,
                dpi: 300.0,
                encoding: RasterEncoding::G4,
            }],
            &path,
        )
        .unwrap();
        let doc = Document::load(&path).unwrap();
        let images: Vec<_> = doc
            .objects
            .values()
            .filter_map(|object| object.as_stream().ok())
            .filter(|stream| {
                stream
                    .dict
                    .get(b"Subtype")
                    .and_then(Object::as_name)
                    .map(|name| name == b"Image")
                    .unwrap_or(false)
            })
            .collect();
        assert_eq!(images.len(), 1);
        assert_eq!(
            images[0]
                .dict
                .get(b"BitsPerComponent")
                .unwrap()
                .as_i64()
                .unwrap(),
            1
        );
        let filter = images[0].dict.get(b"Filter").unwrap().as_name().unwrap();
        assert_eq!(filter, b"CCITTFaxDecode");
    }

    #[test]
    fn ocr_text_layer_uses_pdf_points_not_pixels() {
        let ocr = OcrPage {
            words: vec![crate::ocr::OcrWord {
                text: "测试".into(),
                quad: crate::geom::Quad::new([
                    crate::geom::Point::new(100.0, 50.0),
                    crate::geom::Point::new(250.0, 50.0),
                    crate::geom::Point::new(250.0, 80.0),
                    crate::geom::Point::new(100.0, 80.0),
                ]),
                confidence: 0.9,
            }],
        };
        let ops = text_layer_operations(&ocr, 595.0, 842.0, 72.0 / 300.0);
        let tm = ops
            .iter()
            .find(|op| op.operator == "Tm")
            .expect("text matrix");
        let x = tm.operands[4].as_float().unwrap();
        let y = tm.operands[5].as_float().unwrap();
        assert!((x - 24.0).abs() < 0.01, "x={x}");
        assert!(y > 822.0 && y < 842.0, "y={y}");
    }

    #[test]
    fn export_applies_page_size_padding_and_cached_ocr() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("id-card.pdf");
        let ocr = OcrPage {
            words: vec![crate::ocr::OcrWord {
                text: "姓名".into(),
                quad: crate::geom::Quad::new([
                    crate::geom::Point::new(60.0, 60.0),
                    crate::geom::Point::new(180.0, 60.0),
                    crate::geom::Point::new(180.0, 100.0),
                    crate::geom::Point::new(60.0, 100.0),
                ]),
                confidence: 0.98,
            }],
        };
        build_pdf(
            vec![ExportPage::Image {
                image: Arc::new(RgbaImage::from_pixel(600, 400, Rgba([245, 245, 245, 255]))),
                options: ScanOptions {
                    quad: None,
                    auto_detect: false,
                    deskew: crate::pipeline::DeskewMode::Off,
                    crop: crate::pipeline::CropMode::Off,
                    enhance: Default::default(),
                    dewarp: false,
                    gutter: None,
                    mesh_strength: 0.85,
                    neural_dewarp: false,
                    dpi: 300.0,
                    page_size: crate::layout::PageSize::IdCard,
                    fit: crate::layout::FitMode::Contain,
                    padding: crate::layout::Padding::uniform(2.0),
                },
                encoding: RasterEncoding::Jpeg(85),
                grayscale: false,
                ocr: None,
                ocr_page: Some(Arc::new(ocr)),
            }],
            &path,
            None,
            &[],
        )
        .unwrap();

        let info = inspect_pdf(&path).unwrap();
        assert_eq!(info.len(), 1);
        // 85.6 x 54 mm at 300 dpi; the 2 mm margins stay inside the page.
        assert!((info[0].width_pt - 242.64).abs() < 0.5);
        assert!((info[0].height_pt - 153.12).abs() < 0.5);

        let doc = Document::load(&path).unwrap();
        let mut has_text = false;
        let mut has_to_unicode = false;
        for object in doc.objects.values() {
            if let Ok(stream) = object.as_stream() {
                if stream.content.windows(2).any(|w| w == b"Tj") {
                    has_text = true;
                }
            }
            if let Ok(dict) = object.as_dict()
                && dict.get(b"ToUnicode").is_ok()
            {
                has_to_unicode = true;
            }
        }
        assert!(has_text, "cached OCR should emit a text layer");
        assert!(has_to_unicode, "text layer must carry a ToUnicode map");
    }

    #[test]
    fn export_progress_counts_pages_and_cancel_writes_nothing() {
        let temp = tempfile::TempDir::new().unwrap();
        let path = temp.path().join("progress.pdf");
        let plan = || {
            (0..3)
                .map(|_| ExportPage::Image {
                    image: Arc::new(RgbaImage::from_pixel(64, 64, Rgba([200, 200, 200, 255]))),
                    options: ScanOptions {
                        quad: None,
                        auto_detect: false,
                        deskew: crate::pipeline::DeskewMode::Off,
                        crop: crate::pipeline::CropMode::Off,
                        enhance: Default::default(),
                        dewarp: false,
                        gutter: None,
                        mesh_strength: 0.85,
                        neural_dewarp: false,
                        dpi: 150.0,
                        page_size: crate::layout::PageSize::Auto,
                        fit: crate::layout::FitMode::Contain,
                        padding: crate::layout::Padding::default(),
                    },
                    encoding: RasterEncoding::Jpeg(80),
                    grayscale: false,
                    ocr: None,
                    ocr_page: None,
                })
                .collect::<Vec<_>>()
        };
        let progress = AtomicUsize::new(0);
        let cancel = AtomicBool::new(false);
        build_pdf_with_progress(plan(), &path, None, &[], Some(&progress), Some(&cancel)).unwrap();
        assert_eq!(progress.load(Ordering::Relaxed), 3);
        assert!(path.is_file());

        let cancelled_path = temp.path().join("cancelled.pdf");
        let cancel = AtomicBool::new(true);
        let error =
            build_pdf_with_progress(plan(), &cancelled_path, None, &[], None, Some(&cancel))
                .unwrap_err();
        assert!(error.downcast_ref::<ExportCancelled>().is_some());
        assert!(!cancelled_path.exists());
    }

    #[test]
    fn writes_title_and_bookmarks() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("book.pdf");
        let img = RgbaImage::from_pixel(200, 300, Rgba([250, 250, 250, 255]));
        build_pdf(
            vec![ExportPage::Image {
                image: Arc::new(img),
                options: ScanOptions::default(),
                encoding: RasterEncoding::Jpeg(85),
                grayscale: false,
                ocr: None,
                ocr_page: None,
            }],
            &path,
            Some("My Book"),
            &[PdfBookmark {
                title: "第一章".into(),
                page: 1,
            }],
        )
        .unwrap();
        let doc = Document::load(&path).unwrap();
        let info = doc.trailer.get(b"Info").unwrap().as_reference().unwrap();
        let title = doc
            .get_object(info)
            .unwrap()
            .as_dict()
            .unwrap()
            .get(b"Title")
            .unwrap();
        assert_eq!(title.as_str().unwrap(), b"My Book");
        let root = doc.trailer.get(b"Root").unwrap().as_reference().unwrap();
        let catalog = doc.get_object(root).unwrap().as_dict().unwrap();
        let outlines = catalog.get(b"Outlines").unwrap().as_reference().unwrap();
        let outline = doc.get_object(outlines).unwrap().as_dict().unwrap();
        assert_eq!(outline.get(b"Count").unwrap().as_i64().unwrap(), 1);
    }

    #[test]
    fn merges_two_pdfs() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.pdf");
        let b = dir.path().join("b.pdf");
        let out = dir.path().join("m.pdf");
        let img = RgbaImage::from_pixel(100, 100, Rgba([255, 255, 255, 255]));
        for p in [&a, &b] {
            images_to_pdf(
                &[RasterPage {
                    image: img.clone(),
                    dpi: 100.0,
                    encoding: RasterEncoding::Jpeg(80),
                }],
                p,
            )
            .unwrap();
        }

        merge_pdfs(&[a, b], &out).unwrap();
        assert_eq!(inspect_pdf(&out).unwrap().len(), 2);
        // Saving over an existing PDF must replace it atomically.
        merge_pdfs(&[&out, &out], &out).unwrap();
        assert_eq!(inspect_pdf(&out).unwrap().len(), 4);
    }

    #[test]
    fn merge_keeps_low_source_object_ids_intact() {
        use lopdf::content::{Content, Operation};

        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src.pdf");
        let out = dir.path().join("out.pdf");

        let mut doc = Document::with_version("1.5");
        // Id 1 is also the id PdfAssembler reserves for its page tree; a naive
        // renumbering from 1 would overwrite this content stream.
        let content_id = doc.new_object_id();
        let content = Content {
            operations: vec![Operation::new("q", vec![]), Operation::new("Q", vec![])],
        };
        doc.objects.insert(
            content_id,
            Object::Stream(Stream::new(dictionary! {}, content.encode().unwrap())),
        );
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "MediaBox" => vec![0.into(), 0.into(), 200.into(), 200.into()],
            "Resources" => dictionary! {},
            "Contents" => content_id,
        });
        let pages_id = doc.add_object(dictionary! {
            "Type" => "Pages",
            "Kids" => vec![Object::Reference(page_id)],
            "Count" => 1,
        });
        doc.get_object_mut(page_id)
            .unwrap()
            .as_dict_mut()
            .unwrap()
            .set("Parent", pages_id);
        let catalog_id = doc.add_object(dictionary! {
            "Type" => "Catalog",
            "Pages" => pages_id,
        });
        doc.trailer.set("Root", catalog_id);
        doc.save(&src).unwrap();

        merge_pdfs(&[src], &out).unwrap();
        let merged = Document::load(&out).unwrap();
        let page = merged.get_pages().values().next().copied().unwrap();
        let contents = merged
            .get_object(page)
            .unwrap()
            .as_dict()
            .unwrap()
            .get(b"Contents")
            .unwrap()
            .as_reference()
            .unwrap();
        assert!(
            merged.get_object(contents).unwrap().as_stream().is_ok(),
            "page contents must still resolve to a stream after merging"
        );
    }

    #[test]
    fn classifies_generated_pdf_pages() {
        let dir = tempfile::tempdir().unwrap();
        let raster_path = dir.path().join("raster.pdf");
        let image = RgbaImage::from_pixel(600, 800, Rgba([250, 250, 250, 255]));
        let options = ScanOptions {
            auto_detect: false,
            deskew: crate::pipeline::DeskewMode::Off,
            crop: crate::pipeline::CropMode::Off,
            dewarp: false,
            gutter: None,
            mesh_strength: 0.85,
            neural_dewarp: false,
            ..Default::default()
        };
        build_pdf(
            vec![ExportPage::Image {
                image: Arc::new(image),
                options,
                encoding: RasterEncoding::Jpeg(85),
                grayscale: false,
                ocr: None,
                ocr_page: None,
            }],
            &raster_path,
            None,
            &[],
        )
        .unwrap();
        assert!(is_scanned_pdf_page(&raster_path, 1));

        let text_path = dir.path().join("text.pdf");
        let mut doc = Document::with_version("1.7");
        let pages_id = doc.new_object_id();
        let page_id = doc.new_object_id();
        let content_id = doc.new_object_id();
        let mut page = dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "MediaBox" => vec![0.into(), 0.into(), 595.into(), 842.into()],
            "Contents" => content_id,
        };
        page.set("Resources", dictionary! {});
        doc.set_object(page_id, Object::Dictionary(page));
        doc.set_object(
            content_id,
            Object::Stream(Stream::new(
                dictionary! {},
                b"BT /F1 12 Tf 72 720 Td (hello) Tj ET".to_vec(),
            )),
        );
        let root = doc.new_object_id();
        doc.set_object(
            pages_id,
            Object::Dictionary(dictionary! {
                "Type" => "Pages",
                "Kids" => vec![page_id.into()],
                "Count" => 1,
            }),
        );
        doc.set_object(
            root,
            Object::Dictionary(dictionary! { "Type" => "Catalog", "Pages" => pages_id }),
        );
        doc.trailer.set("Root", root);
        doc.save(&text_path).unwrap();
        assert!(!is_scanned_pdf_page(&text_path, 1));
    }

    #[test]
    fn optimize_downsamples_above_target_dpi() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src.pdf");
        let out = dir.path().join("out.pdf");
        let mut img = RgbaImage::from_pixel(600, 800, Rgba([250, 250, 250, 255]));
        for (x, y, px) in img.enumerate_pixels_mut() {
            if (x / 20 + y / 20) % 2 == 0 {
                px.0 = [30, 30, 30, 255];
            }
        }
        images_to_pdf(
            &[RasterPage {
                image: img,
                dpi: 200.0,
                encoding: RasterEncoding::Jpeg(90),
            }],
            &src,
        )
        .unwrap();

        let report = optimize_pdf(&src, &out, 100.0, 85).unwrap();
        assert_eq!(report.images_reencoded, 1);
        let doc = Document::load(&out).unwrap();
        let (w, h) = doc
            .objects
            .values()
            .filter_map(|o| o.as_stream().ok())
            .find(|s| {
                s.dict
                    .get(b"Subtype")
                    .and_then(Object::as_name)
                    .map(|n| n == b"Image")
                    .unwrap_or(false)
            })
            .map(|s| {
                (
                    s.dict.get(b"Width").and_then(Object::as_i64).unwrap_or(0),
                    s.dict.get(b"Height").and_then(Object::as_i64).unwrap_or(0),
                )
            })
            .unwrap();
        assert_eq!((w, h), (300, 400));
    }

    #[test]
    fn builds_mixed_photo_and_pdf_pages() {
        use crate::pipeline::{CropMode, DeskewMode};

        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src.pdf");
        let out = dir.path().join("mixed.pdf");
        images_to_pdf(
            &[RasterPage {
                image: RgbaImage::from_pixel(200, 300, Rgba([240, 240, 240, 255])),
                dpi: 100.0,
                encoding: RasterEncoding::Jpeg(85),
            }],
            &src,
        )
        .unwrap();

        let plan = vec![
            ExportPage::Image {
                image: Arc::new(RgbaImage::from_pixel(600, 800, Rgba([250, 250, 250, 255]))),
                options: ScanOptions {
                    quad: None,
                    auto_detect: false,
                    deskew: DeskewMode::Off,
                    crop: CropMode::Off,
                    enhance: Default::default(),
                    dewarp: false,
                    gutter: None,
                    mesh_strength: 0.85,
                    neural_dewarp: false,
                    dpi: 300.0,
                    page_size: crate::layout::PageSize::Auto,
                    fit: crate::layout::FitMode::Contain,
                    padding: crate::layout::Padding::default(),
                },
                encoding: RasterEncoding::Jpeg(88),
                grayscale: true,
                ocr: None,
                ocr_page: None,
            },
            ExportPage::Pdf {
                path: src,
                page_number: 1,
                rotation: 90,
            },
        ];
        build_pdf(plan, &out, None, &[]).unwrap();
        assert_eq!(inspect_pdf(&out).unwrap().len(), 2);
        let rendered = crate::render::render_pdf_page(&out, 2, 400).unwrap();
        assert!(rendered.width() > 0 && rendered.height() > 0);
    }
}
