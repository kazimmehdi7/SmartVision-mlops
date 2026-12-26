const LONGEST_DWELLS = 5

export default function StatsPanel({ analytics }) {
  const counts = Object.entries(analytics?.current_counts ?? {}).sort((a, b) => b[1] - a[1])
  const largest = counts[0]?.[1] ?? 1
  const dwells = Object.entries(analytics?.dwell_times ?? {})
    .sort((a, b) => b[1] - a[1])
    .slice(0, LONGEST_DWELLS)
  const tiles = [
    ["Processing FPS", analytics?.fps],
    ["Unique objects", analytics?.total_tracked],
    ["Crossed down", analytics?.line_cross_down],
    ["Crossed up", analytics?.line_cross_up],
  ]

  return (
    <section className="card stats">
      <dl className="tiles">
        {tiles.map(([label, value]) => (
          <div key={label}>
            <dt>{label}</dt>
            <dd>{value ?? "–"}</dd>
          </div>
        ))}
      </dl>

      <h2>In view now</h2>
      {counts.length === 0 && <p>No objects</p>}
      <ul className="bars">
        {counts.map(([name, count]) => (
          <li key={name}>
            <span>{name}</span>
            <span className="track">
              <span className="bar" style={{ width: `${(count / largest) * 100}%` }} />
            </span>
            <strong>{count}</strong>
          </li>
        ))}
      </ul>

      {dwells.length > 0 && (
        <>
          <h2>Longest in view</h2>
          <ul className="dwells">
            {dwells.map(([id, seconds]) => (
              <li key={id}>
                <span>Object #{id}</span>
                <strong>{seconds.toFixed(1)} s</strong>
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  )
}
