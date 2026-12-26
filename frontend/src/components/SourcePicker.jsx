import { useRef, useState } from "react"
import { Smartphone, Upload, Video } from "lucide-react"
import { openCamera, openWebcam, uploadVideo } from "../api"

export default function SourcePicker({ onOpen, onError }) {
  const [busy, setBusy] = useState(null)
  const [cameraUrl, setCameraUrl] = useState("")
  const fileInput = useRef(null)

  const open = async (name, label, createSession) => {
    setBusy(name)
    onError(null)
    try {
      const { session_id: id } = await createSession()
      onOpen({ id, label })
    } catch (err) {
      onError(err.message)
      setBusy(null)
    }
  }

  const handleFile = (event) => {
    const file = event.target.files[0]
    event.target.value = "" // allow picking the same file again
    if (file) open("upload", file.name, () => uploadVideo(file))
  }

  const handleCamera = (event) => {
    event.preventDefault()
    open("camera", "Network camera", () => openCamera(cameraUrl))
  }

  return (
    <main className="sources">
      <section className="card">
        <h2>
          <Upload size={16} aria-hidden /> Video file
        </h2>
        <p>Analyse an mp4, avi, mov or mkv recording.</p>
        <input
          ref={fileInput}
          type="file"
          accept=".mp4,.avi,.mov,.mkv"
          onChange={handleFile}
          aria-label="Video file"
          hidden
        />
        <button className="primary" disabled={!!busy} onClick={() => fileInput.current.click()}>
          {busy === "upload" ? "Uploading…" : "Choose video"}
        </button>
      </section>

      <section className="card">
        <h2>
          <Video size={16} aria-hidden /> Webcam
        </h2>
        <p>Use the camera attached to the machine running the API.</p>
        <button
          className="primary"
          disabled={!!busy}
          onClick={() => open("webcam", "Webcam", openWebcam)}
        >
          Open webcam
        </button>
      </section>

      <section className="card">
        <h2>
          <Smartphone size={16} aria-hidden /> Phone or IP camera
        </h2>
        <p>
          On Android, install “IP Webcam”, join the same Wi-Fi as the API, press “Start server”
          and enter the address it shows followed by /video.
        </p>
        <form onSubmit={handleCamera}>
          <input
            type="url"
            required
            value={cameraUrl}
            onChange={(event) => setCameraUrl(event.target.value)}
            placeholder="http://192.168.0.105:8080/video"
            aria-label="Camera URL"
          />
          <button className="primary" disabled={!!busy}>
            {busy === "camera" ? "Connecting…" : "Connect"}
          </button>
        </form>
      </section>
    </main>
  )
}
