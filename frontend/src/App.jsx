import { useState, useEffect, useRef } from "react"
import axios from "axios"
import {
  BarChart, Bar, XAxis, YAxis,
  CartesianGrid, Tooltip, ResponsiveContainer
} from "recharts"
import {
  Upload, Activity, Camera, TrendingUp,
  Users, ArrowDown, ArrowUp, Video, Wifi,
  WifiOff, Smartphone, X, Info
} from "lucide-react"

const API = "http://localhost:8000"

export default function App() {
  const [mode, setMode]                       = useState("idle")
  const [uploading, setUploading]             = useState(false)
  const [streaming, setStreaming]             = useState(false)
  const [analytics, setAnalytics]             = useState(null)
  const [uploaded, setUploaded]               = useState(false)
  const [chartData, setChartData]             = useState([])
  const [showMobileGuide, setShowMobileGuide] = useState(false)
  const [ipUrl, setIpUrl]                     = useState("")
  const [ipConnected, setIpConnected]         = useState(false)
  const fileRef                               = useRef()
  const intervalRef                           = useRef()

  useEffect(() => {
    if (streaming) {
      intervalRef.current = setInterval(async () => {
        try {
          const res = await axios.get(`${API}/analytics`)
          setAnalytics(res.data)
          if (res.data.current_counts) {
            const data = Object.entries(res.data.current_counts).map(
              ([name, value]) => ({ name, value })
            )
            setChartData(data)
          }
        } catch (err) {
          console.error("Analytics fetch failed", err)
        }
      }, 2000)
    } else {
      clearInterval(intervalRef.current)
    }
    return () => clearInterval(intervalRef.current)
  }, [streaming])

  const handleUpload = async (e) => {
    const file = e.target.files[0]
    if (!file) return
    setUploading(true)
    const form = new FormData()
    form.append("file", file)
    try {
      await axios.post(`${API}/upload-video`, form)
      setUploaded(true)
      setMode("video")
    } catch {
      alert("Upload failed!")
    } finally {
      setUploading(false)
    }
  }

  const handleWebcam = async () => {
    await axios.get(`${API}/stream-webcam`)
    setMode("webcam")
    setUploaded(true)
  }

  const handleIpConnect = async () => {
    if (!ipUrl) return alert("Please enter IP address!")
    try {
      await axios.post(`${API}/set-ip-camera?ip_url=${ipUrl}`)
      setIpConnected(true)
      setMode("ip")
      setUploaded(true)
      setShowMobileGuide(false)
    } catch {
      alert("Failed to connect IP Camera!")
    }
  }

  const handleStream = () => setStreaming(true)

  const handleStop = async () => {
    setStreaming(false)
    await axios.get(`${API}/reset`)
    setAnalytics(null)
    setChartData([])
    setUploaded(false)
    setIpConnected(false)
    setMode("idle")
  }

  return (
    <div style={s.app}>

      <header style={s.header}>
        <div style={s.headerLeft}>
          <div style={s.logo}>
            <Camera size={22} color="#000" />
          </div>
          <div>
            <h1 style={s.title}>SmartVision</h1>
            <p style={s.subtitle}>Real-Time Detection · Tracking · Analytics</p>
          </div>
        </div>
        <div style={s.statusBadge}>
          {streaming
            ? <><Wifi size={14} color="#00ff88" /><span style={{ color: "#00ff88" }}>LIVE</span></>
            : <><WifiOff size={14} color="#555" /><span style={{ color: "#555" }}>OFFLINE</span></>
          }
        </div>
      </header>

      <div style={s.toolbar}>
        <input
          type="file" accept="video/*"
          ref={fileRef} style={{ display: "none" }}
          onChange={handleUpload}
        />

        <button style={s.btnGhost} onClick={() => fileRef.current.click()} disabled={uploading}>
          <Upload size={15} />
          {uploading ? " Uploading..." : " Upload Video"}
        </button>

        <button style={s.btnGhost} onClick={handleWebcam}>
          <Video size={15} />
          {" Use Webcam"}
        </button>

        <button
          style={ipConnected ? s.btnGreenOutline : s.btnGhost}
          onClick={() => setShowMobileGuide(!showMobileGuide)}
        >
          <Smartphone size={15} />
          {ipConnected ? " Mobile Connected ✓" : " Connect Mobile"}
        </button>

        {uploaded && !streaming && (
          <button style={s.btnGreen} onClick={handleStream}>
            <Activity size={15} />
            {" Start Stream"}
          </button>
        )}

        {streaming && (
          <button style={s.btnRed} onClick={handleStop}>
            ⏹ Stop
          </button>
        )}
      </div>

      {showMobileGuide && (
        <div style={s.modal}>
          <div style={s.modalHeader}>
            <div style={s.modalTitleRow}>
              <Smartphone size={18} color="#00ff88" />
              <span style={s.modalTitle}>Connect Mobile Camera</span>
            </div>
            <button style={s.closeBtn} onClick={() => setShowMobileGuide(false)}>
              <X size={16} />
            </button>
          </div>

          <div style={s.steps}>
            <div style={s.step}>
              <div style={s.stepNum}>1</div>
              <div>
                <p style={s.stepTitle}>Download the app</p>
                <p style={s.stepDesc}>
                  Android: Search <strong style={{ color: "#00ff88" }}>"IP Webcam"</strong> on Play Store
                  <br />
                  iPhone: Search <strong style={{ color: "#00ff88" }}>"EpocCam"</strong> on App Store
                </p>
              </div>
            </div>

            <div style={s.step}>
              <div style={s.stepNum}>2</div>
              <div>
                <p style={s.stepTitle}>Connect to same WiFi</p>
                <p style={s.stepDesc}>
                  Both your mobile and PC must be on the
                  <strong style={{ color: "#00ff88" }}> same WiFi network</strong>
                </p>
              </div>
            </div>

            <div style={s.step}>
              <div style={s.stepNum}>3</div>
              <div>
                <p style={s.stepTitle}>Press "Start Server" in the app</p>
                <p style={s.stepDesc}>
                  Your IP address will appear on screen like:
                  <br />
                  <strong style={{ color: "#00ff88" }}>http://192.168.x.x:8080</strong>
                </p>
              </div>
            </div>

            <div style={s.step}>
              <div style={s.stepNum}>4</div>
              <div>
                <p style={s.stepTitle}>Enter your IP below and click Connect</p>
              </div>
            </div>
          </div>

          <div style={s.ipRow}>
            <input
              type="text"
              value={ipUrl}
              onChange={e => setIpUrl(e.target.value)}
              placeholder="http://192.168.x.x:8080/video"
              style={s.ipInput}
            />
            <button style={s.btnGreen} onClick={handleIpConnect}>
              Connect
            </button>
          </div>

          <div style={s.infoRow}>
            <Info size={12} color="#444" />
            <span style={s.infoText}>
              Add /video at the end of URL — e.g. http://192.168.x.x:8080/video
            </span>
          </div>
        </div>
      )}

      <div style={s.grid}>

        <div style={s.card}>
          <div style={s.cardHeader}>
            <Camera size={16} color="#00ff88" />
            <span style={s.cardTitle}>
              Live Stream
              {mode === "ip"     && <span style={s.modeBadge}>📱 Mobile</span>}
              {mode === "webcam" && <span style={s.modeBadge}>💻 Webcam</span>}
              {mode === "video"  && <span style={s.modeBadge}>🎬 Video</span>}
            </span>
            {streaming && <span style={s.liveDot} />}
          </div>

          {streaming ? (
            <img src={`${API}/stream`} alt="stream" style={s.streamImg} />
          ) : (
            <div style={s.placeholder}>
              <Camera size={52} color="#1a1a1a" />
              <p style={s.placeholderText}>
                Upload a video, use Webcam<br />
                or connect Mobile — then click Start Stream
              </p>
            </div>
          )}
        </div>

        <div style={s.card}>
          <div style={s.cardHeader}>
            <TrendingUp size={16} color="#00ff88" />
            <span style={s.cardTitle}>Live Analytics</span>
          </div>

          {analytics ? (
            <div>
              {[
                { icon: "⚡",                                          label: "FPS",           value: analytics.fps,              color: "#fff"     },
                { icon: <Users size={13}/>,                            label: "Total Tracked", value: analytics.total_tracked,    color: "#fff"     },
                { icon: <ArrowDown size={13} color="#ff6b6b" />,       label: "Cross Down",    value: analytics.line_cross_down,  color: "#ff6b6b"  },
                { icon: <ArrowUp   size={13} color="#00ff88" />,       label: "Cross Up",      value: analytics.line_cross_up,    color: "#00ff88"  },
              ].map((item, i) => (
                <div key={i} style={s.statRow}>
                  <span style={s.statLabel}>{item.icon} {item.label}</span>
                  <span style={{ ...s.statVal, color: item.color }}>{item.value}</span>
                </div>
              ))}

              <p style={s.sectionLabel}>CURRENT OBJECTS</p>
              {Object.entries(analytics.current_counts || {}).map(([cls, cnt]) => (
                <div key={cls} style={s.objRow}>
                  <span style={s.objName}>{cls}</span>
                  <div style={s.objBarWrap}>
                    <div style={{ ...s.objBar, width: `${Math.min(cnt * 15, 100)}%` }} />
                  </div>
                  <span style={s.objCount}>{cnt}</span>
                </div>
              ))}

              {Object.keys(analytics.dwell_times || {}).length > 0 && (
                <>
                  <p style={s.sectionLabel}>DWELL TIMES</p>
                  {Object.entries(analytics.dwell_times).slice(0, 4).map(([id, t]) => (
                    <div key={id} style={s.statRow}>
                      <span style={s.statLabel}>ID: {id}</span>
                      <span style={{ ...s.statVal, fontSize: 14 }}>{t}s</span>
                    </div>
                  ))}
                </>
              )}
            </div>
          ) : (
            <div style={s.placeholder}>
              <Activity size={40} color="#1a1a1a" />
              <p style={s.placeholderText}>Start stream to see analytics</p>
            </div>
          )}
        </div>
      </div>

      {chartData.length > 0 && (
        <div style={{ ...s.card, marginTop: 16 }}>
          <div style={s.cardHeader}>
            <TrendingUp size={16} color="#00ff88" />
            <span style={s.cardTitle}>Object Distribution</span>
          </div>
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={chartData} barSize={40}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1a1a1a" />
              <XAxis dataKey="name" stroke="#555" tick={{ fill: "#888" }} />
              <YAxis stroke="#555" tick={{ fill: "#888" }} />
              <Tooltip
                contentStyle={{ background: "#111", border: "1px solid #222", borderRadius: 8 }}
                labelStyle={{ color: "#fff" }}
              />
              <Bar dataKey="value" fill="#00ff88" radius={[6, 6, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

    </div>
  )
}

const s = {
  app: {
    minHeight: "100vh",
    background: "#080808",
    color: "#fff",
    fontFamily: "'Segoe UI', system-ui, sans-serif",
    padding: "20px 28px",
  },
  header: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: 20,
    paddingBottom: 16,
    borderBottom: "1px solid #141414",
  },
  headerLeft: {
    display: "flex",
    alignItems: "center",
    gap: 14,
  },
  logo: {
    width: 40, height: 40,
    background: "#00ff88",
    borderRadius: 10,
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
  },
  title: {
    margin: 0,
    fontSize: 22,
    fontWeight: 700,
    color: "#fff",
    letterSpacing: "-0.5px",
  },
  subtitle: {
    margin: 0,
    fontSize: 12,
    color: "#444",
  },
  statusBadge: {
    display: "flex",
    alignItems: "center",
    gap: 6,
    background: "#111",
    border: "1px solid #1a1a1a",
    padding: "6px 14px",
    borderRadius: 20,
    fontSize: 12,
    fontWeight: 600,
    letterSpacing: 1,
  },
  toolbar: {
    display: "flex",
    gap: 10,
    marginBottom: 16,
    flexWrap: "wrap",
  },
  btnGhost: {
    display: "flex",
    alignItems: "center",
    gap: 6,
    background: "#111",
    color: "#ccc",
    border: "1px solid #222",
    padding: "9px 16px",
    borderRadius: 8,
    cursor: "pointer",
    fontSize: 13,
    fontWeight: 500,
  },
  btnGreen: {
    display: "flex",
    alignItems: "center",
    gap: 6,
    background: "#00ff88",
    color: "#000",
    border: "none",
    padding: "9px 18px",
    borderRadius: 8,
    cursor: "pointer",
    fontSize: 13,
    fontWeight: 700,
  },
  btnGreenOutline: {
    display: "flex",
    alignItems: "center",
    gap: 6,
    background: "transparent",
    color: "#00ff88",
    border: "1px solid #00ff88",
    padding: "9px 16px",
    borderRadius: 8,
    cursor: "pointer",
    fontSize: 13,
    fontWeight: 600,
  },
  btnRed: {
    background: "#ff3333",
    color: "#fff",
    border: "none",
    padding: "9px 18px",
    borderRadius: 8,
    cursor: "pointer",
    fontSize: 13,
    fontWeight: 700,
  },
  modal: {
    background: "#0f0f0f",
    border: "1px solid #1e1e1e",
    borderRadius: 14,
    padding: 20,
    marginBottom: 16,
  },
  modalHeader: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: 16,
  },
  modalTitleRow: {
    display: "flex",
    alignItems: "center",
    gap: 8,
  },
  modalTitle: {
    fontSize: 15,
    fontWeight: 600,
    color: "#fff",
  },
  closeBtn: {
    background: "transparent",
    border: "none",
    color: "#555",
    cursor: "pointer",
    padding: 4,
  },
  steps: {
    display: "flex",
    flexDirection: "column",
    gap: 12,
    marginBottom: 16,
  },
  step: {
    display: "flex",
    gap: 12,
    alignItems: "flex-start",
  },
  stepNum: {
    width: 24,
    height: 24,
    background: "#00ff88",
    color: "#000",
    borderRadius: "50%",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    fontSize: 12,
    fontWeight: 700,
    flexShrink: 0,
    marginTop: 2,
  },
  stepTitle: {
    margin: 0,
    fontSize: 13,
    fontWeight: 600,
    color: "#ccc",
    marginBottom: 4,
  },
  stepDesc: {
    margin: 0,
    fontSize: 12,
    color: "#555",
    lineHeight: 1.6,
  },
  ipRow: {
    display: "flex",
    gap: 10,
    marginBottom: 10,
  },
  ipInput: {
    flex: 1,
    background: "#111",
    border: "1px solid #222",
    color: "#fff",
    padding: "9px 14px",
    borderRadius: 8,
    fontSize: 13,
    outline: "none",
  },
  infoRow: {
    display: "flex",
    alignItems: "center",
    gap: 6,
  },
  infoText: {
    fontSize: 11,
    color: "#444",
  },
  grid: {
    display: "grid",
    gridTemplateColumns: "1fr 320px",
    gap: 16,
  },
  card: {
    background: "#0f0f0f",
    borderRadius: 14,
    padding: 18,
    border: "1px solid #141414",
  },
  cardHeader: {
    display: "flex",
    alignItems: "center",
    gap: 8,
    marginBottom: 14,
  },
  cardTitle: {
    fontSize: 14,
    fontWeight: 600,
    color: "#ccc",
    flex: 1,
    display: "flex",
    alignItems: "center",
    gap: 8,
  },
  modeBadge: {
    fontSize: 11,
    background: "#1a1a1a",
    padding: "2px 8px",
    borderRadius: 10,
    color: "#666",
  },
  liveDot: {
    width: 8, height: 8,
    background: "#ff3333",
    borderRadius: "50%",
    boxShadow: "0 0 6px #ff3333",
  },
  streamImg: {
    width: "100%",
    borderRadius: 10,
    display: "block",
  },
  placeholder: {
    height: 380,
    display: "flex",
    flexDirection: "column",
    alignItems: "center",
    justifyContent: "center",
    gap: 12,
    background: "#080808",
    borderRadius: 10,
  },
  placeholderText: {
    color: "#333",
    fontSize: 13,
    textAlign: "center",
    lineHeight: 1.8,
  },
  statRow: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    padding: "10px 12px",
    background: "#080808",
    borderRadius: 8,
    marginBottom: 6,
  },
  statLabel: {
    color: "#666",
    fontSize: 13,
    display: "flex",
    alignItems: "center",
    gap: 6,
  },
  statVal: {
    fontWeight: 700,
    fontSize: 18,
  },
  sectionLabel: {
    color: "#333",
    fontSize: 10,
    letterSpacing: 1.5,
    textTransform: "uppercase",
    marginTop: 16,
    marginBottom: 8,
  },
  objRow: {
    display: "flex",
    alignItems: "center",
    gap: 8,
    marginBottom: 6,
  },
  objName: {
    color: "#888",
    fontSize: 12,
    width: 60,
  },
  objBarWrap: {
    flex: 1,
    background: "#111",
    borderRadius: 4,
    height: 6,
    overflow: "hidden",
  },
  objBar: {
    height: "100%",
    background: "#00ff88",
    borderRadius: 4,
    transition: "width 0.3s ease",
  },
  objCount: {
    color: "#00ff88",
    fontWeight: 700,
    fontSize: 13,
    width: 24,
    textAlign: "right",
  },
}