//! Quality-preserving scanned-document engine.

pub mod crop;
pub mod detect;
pub mod dewarp;
pub mod geom;
pub mod image_io;
pub mod layout;
pub mod neural;
pub mod ocr;
pub mod pdf;
pub mod pipeline;
pub mod project;
pub mod quality;
pub mod render;
pub mod scene;
pub mod spread;

pub use pipeline::{
    EnhanceOptions, PageResult, PipelineStage, PipelineState, Point, Quad, ScanOptions,
    ScanPipeline, process_image, process_image_scaled,
};
