import { useEffect, useState } from "react"
import { getAnalytics } from "./api"

const POLL_MS = 1000
const HISTORY_LENGTH = 120

/** Poll a session until it finishes. Remount (via key) to start over for a new session. */
export function useAnalytics(sessionId) {
  const [analytics, setAnalytics] = useState(null)
  const [history, setHistory] = useState([])
  const [error, setError] = useState(null)

  useEffect(() => {
    let timer
    let cancelled = false

    async function poll() {
      try {
        const data = await getAnalytics(sessionId)
        if (cancelled) return
        setAnalytics(data)
        setError(null)
        if (data.frames > 0) {
          const objects = Object.values(data.current_counts).reduce((sum, n) => sum + n, 0)
          setHistory((past) => [...past, objects].slice(-HISTORY_LENGTH))
        }
        if (data.status === "finished" || data.status === "failed") return
      } catch (err) {
        if (cancelled) return
        setError(err.message)
      }
      timer = setTimeout(poll, POLL_MS)
    }

    poll()
    return () => {
      cancelled = true
      clearTimeout(timer)
    }
  }, [sessionId])

  return { analytics, history, error }
}
