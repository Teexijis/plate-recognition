import { useEffect, useState } from 'react'
import type { ReactNode } from 'react'
import { getImages, getPreviewUrl, processImage } from './api'
import type { Box, DatasetImage, DetectionCandidate, Detector, PlateResult, ProcessResult } from './types'

const detectorNames = { classical: 'Классический метод', yolo: 'YOLO' }

function Picture({ title, src, overlay }: {
  title: string
  src: string | null
  overlay?: (width: number, height: number) => ReactNode
}) {
  const [size, setSize] = useState<{ src: string; width: number; height: number }>()

  return (
    <figure>
      {src ? (
        <div className="picture">
          <img
            key={src}
            src={src}
            alt={title}
            onLoad={({ currentTarget: img }) =>
              setSize({ src, width: img.naturalWidth, height: img.naturalHeight })
            }
          />
          {overlay && size?.src === src && (
            <svg viewBox={`0 0 ${size.width} ${size.height}`} aria-hidden="true">
              {overlay(size.width, size.height)}
            </svg>
          )}
        </div>
      ) : <p className="placeholder">Изображение отсутствует</p>}
      <figcaption>{title}</figcaption>
    </figure>
  )
}

function detectionBoxes(boxes: Box[]) {
  return boxes.map(([x1, y1, x2, y2], index) => (
    <rect key={index} x={x1} y={y1} width={x2 - x1} height={y2 - y1} />
  ))
}

function DetectionView({ title, photo, candidates }: {
  title: string
  photo: string
  candidates: DetectionCandidate[]
}) {
  return (
    <section>
      <h3>{title}</h3>
      <p>Кандидатов {candidates.length}</p>
      <Picture
        title="Области с номерами"
        src={photo}
        overlay={() => detectionBoxes(candidates.map(candidate => candidate.box))}
      />
      {candidates.length === 0 && <p>Номера не найдены.</p>}
      <div className="thumbnails">
        {candidates.map((candidate, index) => (
          <Picture key={index} title={`Кандидат ${index + 1}`} src={candidate.cropped_plate} />
        ))}
      </div>
    </section>
  )
}

function PlateStages({ plate, useGeometry }: { plate: PlateResult; useGeometry: boolean }) {
  const { ocr_result: ocr, corners, sides } = plate
  const geometryStatus = plate.geometry_success
    ? 'Коррекция выполнена.'
    : 'Коррекцию выполнить не удалось.'

  return (
    <>
      {useGeometry ? (
        <details>
          <summary>Геометрическая коррекция</summary>
          <p>{geometryStatus}</p>
          <div className="image-grid">
            <Picture title="Вырезанный номер" src={plate.cropped_plate} />
            <Picture title="Границы Кэнни" src={plate.edges} />
            <Picture
              title="Выбранные стороны и углы"
              src={plate.cropped_plate}
              overlay={(width, height) => (
                <>
                  {sides && Object.entries(sides).map(([name, { rho, theta }]) => {
                    // Точка на прямой Хафа и направление вдоль неё.
                    const cos = Math.cos(theta)
                    const sin = Math.sin(theta)
                    const x = rho * cos
                    const y = rho * sin
                    const length = width + height
                    return (
                      <line key={name}
                        x1={x - length * sin} y1={y + length * cos}
                        x2={x + length * sin} y2={y - length * cos}
                      />
                    )
                  })}
                  {corners?.map(([x, y], index) => (
                    <circle key={index} cx={x} cy={y} r={width * 0.012} />
                  ))}
                </>
              )}
            />
            <Picture
              title={plate.geometry_success ? 'После проектного преобразования' : 'Фрагмент, переданный в OCR'}
              src={plate.rectified_plate}
            />
          </div>
          {!sides && <p>Выбранные стороны отсутствуют.</p>}
          {corners ? (
            <ol className="coordinates">
              {corners.map(([x, y], index) => (
                <li key={index}>({x.toFixed(1)}, {y.toFixed(1)})</li>
              ))}
            </ol>
          ) : <p>Координаты углов отсутствуют.</p>}
        </details>
      ) : (
        <section>
          <h3>Геометрическая коррекция</h3>
          <p>Коррекция перспективы отключена. В OCR передан исходный вырезанный номер</p>
        </section>
      )}

      <details>
        <summary>Освещённость и сегментация</summary>
        <div className="image-grid">
          <Picture title="Полутоновое изображение" src={ocr.debug.gray_canonical} />
          <Picture title="После коррекции освещённости" src={ocr.debug.corrected} />
          <Picture title="Бинарное изображение" src={ocr.debug.binary} />
          <Picture
            title="Очищенное бинарное изображение и рамки символов"
            src={ocr.debug.cleaned_binary}
            overlay={() => ocr.debug.segmented_chars?.map(({ bbox: [x, y, width, height] }, index) => (
              <rect key={index} x={x} y={y} width={width} height={height} />
            ))}
          />
        </div>
        {!ocr.debug.segmented_chars?.length && <p>Рамки символов отсутствуют.</p>}
      </details>

      <section className="recognition">
        <h3>Распознавание</h3>
        <p className="plate-text">{ocr.text || 'Текст не распознан'}</p>
        <p>Средняя оценка сходства {ocr.mean_similarity.toFixed(3)}</p>
        <div className="thumbnails">
          {ocr.char_predictions.map(({ char, score, normalized_mask }, index) => (
            <Picture key={index} title={`${char} (сходство ${score.toFixed(3)})`} src={normalized_mask} />
          ))}
        </div>
      </section>
    </>
  )
}

export default function App() {
  const [images, setImages] = useState<DatasetImage[] | null>(null)
  const [imageIndex, setImageIndex] = useState(0)
  const [detector, setDetector] = useState<Detector>('yolo')
  const [useGeometry, setUseGeometry] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [completed, setCompleted] = useState<{ result: ProcessResult; useGeometry: boolean } | null>(null)
  const [plateIndex, setPlateIndex] = useState(0)

  useEffect(() => {
    getImages().then(setImages).catch((error: Error) => setError(error.message))
  }, [])

  const image = images?.[imageIndex]
  const photo = image ? getPreviewUrl(image) : null
  const result = completed?.result
  const classical = result?.classical_detection
  const filteredBoxes = classical?.filtered_boxes
  const plate = result?.plates[plateIndex]

  function changeImage(index: number) {
    setImageIndex(index)
    setCompleted(null)
    setError('')
  }

  async function handleProcess() {
    if (!image || busy) return

    setBusy(true)
    setError('')
    setCompleted(null)
    try {
      const result = await processImage({ image_id: image.image_id, detector, use_geometry: useGeometry })
      setPlateIndex(0)
      setCompleted({ result, useGeometry })
    } catch (error) {
      setError(error instanceof Error ? error.message : 'Не удалось обработать изображение.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <main>
      <h1>Распознавание автомобильных номеров</h1>
      <div className="layout">
        <section className="panel" aria-labelledby="input-title">
          <h2 id="input-title">Исходная фотография</h2>
          {image && images && (
            <>
              <Picture key={image.image_id} title={image.filename} src={photo} />
              <div className="navigation">
                <button disabled={busy || imageIndex === 0} onClick={() => changeImage(imageIndex - 1)}>
                  Назад
                </button>
                <span>{imageIndex + 1} из {images.length}</span>
                <button disabled={busy || imageIndex === images.length - 1} onClick={() => changeImage(imageIndex + 1)}>
                  Далее
                </button>
              </div>
            </>
          )}
          {images?.length === 0 && <p>В выборке нет фотографий.</p>}
          {images === null && !error && <p role="status">Загрузка списка фотографий…</p>}
          <fieldset disabled={busy || !image}>
            <label>
              Детектор
              <select value={detector} onChange={event => setDetector(event.target.value as Detector)}>
                <option value="classical">{detectorNames.classical}</option>
                <option value="yolo">{detectorNames.yolo}</option>
              </select>
            </label>
            <label className="checkbox">
              <input type="checkbox" checked={useGeometry} onChange={event => setUseGeometry(event.target.checked)} />
              Коррекция перспективы
            </label>
            <button className="primary" onClick={handleProcess}>Обработать изображение</button>
          </fieldset>
          {error && <p role="alert" className="error">{error}</p>}
        </section>

        <section className="panel" aria-labelledby="results-title" aria-busy={busy}>
          <h2 id="results-title">Результаты обработки</h2>
          {busy && <p role="status">Обработка изображения…</p>}
          {!busy && !result && <p className="muted">Результаты появятся после обработки фотографии.</p>}
          {result && classical && photo && (
            <>
              <h3>Обнаружение номеров</h3>
              <div className="image-grid">
                <DetectionView title={detectorNames.classical} photo={photo} candidates={classical.candidates} />
                <DetectionView title={detectorNames.yolo} photo={photo} candidates={result.yolo_detection.candidates} />
              </div>
              <details>
                <summary>Этапы классического детектора</summary>
                <p>Порог Оцу {classical.threshold ?? '—'}</p>
                <div className="image-grid">
                  <Picture title="Полутоновое изображение" src={classical.gray} />
                  <Picture title="После размытия" src={classical.blurred} />
                  <Picture title="После нормализации" src={classical.normalized} />
                  <Picture title="После бинаризации" src={classical.binary} />
                  <Picture title="После морфологического открытия" src={classical.opened} />
                  <Picture title="После морфологического закрытия" src={classical.closed} />
                  {filteredBoxes ? (
                    <Picture
                      title={`Области после фильтрации (${filteredBoxes.length})`}
                      src={photo}
                      overlay={() => detectionBoxes(filteredBoxes)}
                    />
                  ) : <p>Данные об областях после фильтрации отсутствуют.</p>}
                </div>
              </details>

              <h3>Обработка номеров ({detectorNames[result.detector]})</h3>
              {!plate && <p>Выбранный детектор не нашёл номеров.</p>}
              {result.plates.length > 1 && (
                <label className="plate-select">
                  Номер для просмотра
                  <select value={plateIndex} onChange={event => setPlateIndex(Number(event.target.value))}>
                    {result.plates.map((_, index) => (
                      <option key={index} value={index}>Номер {index + 1}</option>
                    ))}
                  </select>
                </label>
              )}
              {plate && completed && <PlateStages key={plateIndex} plate={plate} useGeometry={completed.useGeometry} />}
            </>
          )}
        </section>
      </div>
    </main>
  )
}
