export type Detector = 'classical' | 'yolo'

export type Box = [number, number, number, number]
type Point = [number, number]

export interface DatasetImage {
  image_id: string
  filename: string
  preview_url: string
}

export interface ProcessRequest {
  image_id: string
  detector: Detector
  use_geometry: boolean
}

export interface DetectionCandidate {
  box: Box
  score: number
  cropped_plate: string | null
}

interface Detection {
  candidates: DetectionCandidate[]
}

interface ClassicalDetection extends Detection {
  gray: string | null
  blurred: string | null
  normalized: string | null
  threshold: number | null
  binary: string | null
  opened: string | null
  closed: string | null
  filtered_boxes: Box[] | null
}

interface Side {
  rho: number
  theta: number
  votes: number
}

interface OCRResult {
  text: string
  mean_similarity: number
  char_predictions: {
    char: string
    score: number
    bbox: Box
    normalized_mask: string | null
  }[]
  debug: {
    gray_canonical: string | null
    corrected: string | null
    binary: string | null
    cleaned_binary: string | null
    segmented_chars: { bbox: Box; zone: 'main' | 'region' }[] | null
  }
}

export interface PlateResult extends DetectionCandidate {
  edges: string | null
  sides: Record<'top' | 'bottom' | 'left' | 'right', Side> | null
  corners: [Point, Point, Point, Point] | null
  rectified_plate: string | null
  geometry_success: boolean
  ocr_result: OCRResult
}

export interface ProcessResult {
  detector: Detector
  classical_detection: ClassicalDetection
  yolo_detection: Detection
  plates: PlateResult[]
}
