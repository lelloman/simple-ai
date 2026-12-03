//! Image embedding and face analysis request options and response types.

use serde::{Deserialize, Serialize};

/// Largest number of texts in one image-text embedding request.
pub const MAX_IMAGE_TEXT_INPUTS: usize = 256;

/// Multipart `options` for `/v1/images/embeddings`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageEmbeddingOptions {
    /// Image embedding model id, for example "siglip2-base".
    pub model: String,
}

/// One image embedding. Vectors are L2-normalized, so a dot product with a
/// text embedding from the same model is their cosine similarity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageEmbeddingResponse {
    pub object: String,
    pub model: String,
    pub embedding: Vec<f32>,
    pub dim: u32,
}

/// JSON body for `/v1/images/text-embeddings`: texts embedded into the same
/// space as the model's image embeddings, for searching images by text.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageTextEmbeddingRequest {
    pub model: String,
    pub input: Vec<String>,
}

impl ImageTextEmbeddingRequest {
    pub fn validate(&self) -> Result<(), String> {
        if self.input.is_empty() || self.input.len() > MAX_IMAGE_TEXT_INPUTS {
            return Err(format!(
                "input must contain between 1 and {MAX_IMAGE_TEXT_INPUTS} texts"
            ));
        }
        if self
            .input
            .iter()
            .any(|text| text.trim().is_empty() || text.len() > 4096)
        {
            return Err("each input text must be non-empty and at most 4096 bytes".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageTextEmbedding {
    pub index: usize,
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageTextEmbeddingResponse {
    pub object: String,
    pub model: String,
    pub data: Vec<ImageTextEmbedding>,
    pub dim: u32,
}

/// Multipart `options` for `/v1/faces`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FaceOptions {
    /// Face model id, for example "buffalo-l".
    pub model: String,
    /// Drop detections scoring below this (0-1). Provider default when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_score: Option<f32>,
    /// Keep at most this many faces, largest first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_faces: Option<u32>,
}

impl FaceOptions {
    pub fn validate(&self) -> Result<(), String> {
        if let Some(score) = self.min_score {
            if !(0.0..=1.0).contains(&score) {
                return Err("min_score must be between 0 and 1".into());
            }
        }
        if let Some(max) = self.max_faces {
            if max == 0 || max > 1000 {
                return Err("max_faces must be between 1 and 1000".into());
            }
        }
        Ok(())
    }
}

/// One detected face. Coordinates are pixels in the image as stored, after
/// applying any EXIF orientation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Face {
    /// `[x1, y1, x2, y2]`.
    pub bbox: [f32; 4],
    /// Detection confidence, 0-1.
    pub score: f32,
    /// Five points: left eye, right eye, nose, left and right mouth corners.
    #[serde(default)]
    pub landmarks: Vec<[f32; 2]>,
    /// L2-normalized identity embedding: the same person gives a high dot product.
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaceResponse {
    pub object: String,
    pub model: String,
    pub width: u32,
    pub height: u32,
    pub dim: u32,
    pub faces: Vec<Face>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validation() {
        let mut request = ImageTextEmbeddingRequest {
            model: "m".into(),
            input: vec!["a dog".into()],
        };
        assert!(request.validate().is_ok());
        request.input = vec![" ".into()];
        assert!(request.validate().is_err());
        request.input = vec![];
        assert!(request.validate().is_err());

        let mut options: FaceOptions = serde_json::from_str(r#"{"model":"f"}"#).unwrap();
        assert!(options.validate().is_ok());
        options.min_score = Some(1.5);
        assert!(options.validate().is_err());
        options.min_score = None;
        options.max_faces = Some(0);
        assert!(options.validate().is_err());
        assert!(serde_json::from_str::<FaceOptions>(r#"{"model":"f","x":1}"#).is_err());
    }
}
