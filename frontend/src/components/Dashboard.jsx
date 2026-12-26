import { useState } from "react"
import { Flame, Square } from "lucide-react"
import { heatmapUrl, streamUrl } from "../api"
import { useAnalytics } from "../useAnalytics"
import ActivityChart from "./ActivityChart"
import StatsPanel from "./StatsPanel"

const STATUS_LABELS = {
  ready: "Connecting",
  streaming: "Live",
  finished: "Finished",
  failed: "Failed",
}

export default function Dashboard({ session, onStop }) {
  const { analytics, history, error } = useAnalytics(session.id)
  const [showHeatmap, setShowHeatmap] = useState(false)
  const status = analytics?.status ?? "ready"
  const hasFrames = analytics?.frames > 0
  const message = error ?? analytics?.error

  return (
    <main>
      <div className="toolbar">
        <span className={`status ${status}`} role="status">
          {STATUS_LABELS[status]}
        </span>
        <span className="source-name">{session.label}</span>
        <button
          aria-pressed={showHeatmap}
          disabled={!hasFrames}
          onClick={() => setShowHeatmap((shown) => !shown)}
        >
          <Flame size={15} aria-hidden /> Heatmap
        </button>
        <button className="danger" onClick={onStop}>
          <Square size={13} aria-hidden /> {status === "streaming" ? "Stop" : "Close"}
        </button>
      </div>

      {message && (
        <p className="error" role="alert">
          {message}
        </p>
      )}

      <div className="dashboard">
        <section className="card video">
          {/* The stream stays mounted under the heatmap: removing it would stop processing. */}
          <img src={streamUrl(session.id)} alt="Annotated video stream" />
          {showHeatmap && (
            <img
              className="heatmap"
              src={heatmapUrl(session.id, analytics.frames)}
              alt="Activity heatmap"
            />
          )}
          {!hasFrames && status !== "failed" && <p className="waiting">Waiting for frames…</p>}
        </section>
        <StatsPanel analytics={analytics} />
      </div>

      {history.length > 1 && <ActivityChart values={history} />}
    </main>
  )
}
