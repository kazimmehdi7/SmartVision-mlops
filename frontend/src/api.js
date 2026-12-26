// Empty by default: the dev server and nginx both proxy /api to the backend.
const BASE = `${import.meta.env.VITE_API_URL ?? ""}/api/sessions`

async function request(path, options) {
  const response = await fetch(BASE + path, options)
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    const detail = typeof body?.detail === "string" ? body.detail : null
    throw new Error(detail ?? `Request failed (${response.status})`)
  }
  return response.status === 204 ? null : response.json()
}

export function uploadVideo(file) {
  const body = new FormData()
  body.append("file", file)
  return request("/upload", { method: "POST", body })
}

export const openWebcam = () => request("/webcam", { method: "POST" })

export const openCamera = (url) =>
  request("/camera", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url }),
  })

export const getAnalytics = (id) => request(`/${id}/analytics`)
export const deleteSession = (id) => request(`/${id}`, { method: "DELETE" })
export const streamUrl = (id) => `${BASE}/${id}/stream`
export const heatmapUrl = (id, version) => `${BASE}/${id}/heatmap?v=${version}`
