
import type { DatasetImage, ProcessRequest, ProcessResult } from './types'

const apiUrl = 'http://127.0.0.1:8000'

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(apiUrl + path, options)

  if (!response.ok) {
    throw new Error(`Ошибка запроса (HTTP ${response.status}).`)
  }

  return response.json()
}

export function getImages() {
  return request<DatasetImage[]>('/api/dataset/images')
}

export function getPreviewUrl(image: DatasetImage) {
  return apiUrl + image.preview_url
}

export function processImage(data: ProcessRequest) {
  return request<ProcessResult>('/api/process', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  })
}
