import { useState } from "react"

const WIDTH = 1000
const HEIGHT = 140

/** Area chart of objects in view, one point per poll, newest on the right. */
export default function ActivityChart({ values }) {
  const [hovered, setHovered] = useState(null)
  const max = Math.max(...values, 1)
  const last = values.length - 1
  const x = (index) => (index / last) * WIDTH
  const y = (value) => HEIGHT - (value / max) * (HEIGHT - 4)
  const line = values.map((value, index) => `${x(index)},${y(value)}`).join(" ")
  const active = hovered === null ? null : Math.min(hovered, last)

  const handleMove = (event) => {
    const { left, width } = event.currentTarget.getBoundingClientRect()
    const position = (event.clientX - left) / width
    setHovered(Math.max(0, Math.min(last, Math.round(position * last))))
  }

  return (
    <section className="card chart">
      <h2>Objects in view over time</h2>
      <div className="plot">
        <span className="axis top">{max}</span>
        <span className="axis bottom">0</span>
        <div className="canvas" onPointerMove={handleMove} onPointerLeave={() => setHovered(null)}>
          <svg
            viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
            preserveAspectRatio="none"
            role="img"
            aria-label={`Objects in view, currently ${values[last]}, peak ${Math.max(...values)}`}
          >
            <polygon className="area" points={`0,${HEIGHT} ${line} ${WIDTH},${HEIGHT}`} />
            <polyline className="line" points={line} />
            {active !== null && (
              <line className="crosshair" x1={x(active)} x2={x(active)} y1="0" y2={HEIGHT} />
            )}
          </svg>
          {active !== null && (
            <span className="tooltip" style={{ left: `${(active / last) * 100}%` }}>
              <strong>{values[active]}</strong>{" "}
              {active === last ? "now" : `about ${last - active} s ago`}
            </span>
          )}
        </div>
      </div>
    </section>
  )
}
