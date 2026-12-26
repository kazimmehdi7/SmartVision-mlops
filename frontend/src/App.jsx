import { useState } from "react"
import { Camera } from "lucide-react"
import { deleteSession } from "./api"
import Dashboard from "./components/Dashboard"
import SourcePicker from "./components/SourcePicker"

export default function App() {
  const [session, setSession] = useState(null)
  const [error, setError] = useState(null)

  const stop = async () => {
    const { id } = session
    setSession(null)
    setError(null)
    try {
      await deleteSession(id)
    } catch (err) {
      setError(err.message)
    }
  }

  return (
    <div className="app">
      <header className="header">
        <span className="logo">
          <Camera size={22} aria-hidden />
        </span>
        <div>
          <h1>SmartVision</h1>
          <p>Real-time detection, tracking and analytics</p>
        </div>
      </header>

      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}

      {session ? (
        <Dashboard key={session.id} session={session} onStop={stop} />
      ) : (
        <SourcePicker onOpen={setSession} onError={setError} />
      )}
    </div>
  )
}
