import React, { useEffect, useState } from 'react'
import axios from 'axios'
import { Activity, Layers, Play, ShieldCheck, Upload } from 'lucide-react'
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts'

const API_BASE = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'

export default function App() {
  const [tab, setTab] = useState('studio')
  const [apiOnline, setApiOnline] = useState(false)
  const [samples, setSamples] = useState([])
  const [selectedSample, setSelectedSample] = useState('fault_dhi_01')
  const [file, setFile] = useState(null)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [metrics, setMetrics] = useState(null)

  const [showFaults, setShowFaults] = useState(true)
  const [showHorizons, setShowHorizons] = useState(true)
  const [showDhi, setShowDhi] = useState(true)
  const [opacity, setOpacity] = useState(0.85)

  useEffect(() => {
    axios.get(`${API_BASE}/health`).then(() => setApiOnline(true)).catch(() => setApiOnline(false))
    axios.get(`${API_BASE}/api/sample-sections`).then((r) => setSamples(r.data.samples || [])).catch(() => {})
    axios.get(`${API_BASE}/api/metrics`).then((r) => setMetrics(r.data)).catch(() => {})
  }, [])

  const runInterpretation = async (sampleOverride) => {
    setLoading(true)
    try {
      const form = new FormData()
      if (file && !sampleOverride) {
        form.append('file', file)
      } else {
        form.append('sample_id', sampleOverride || selectedSample)
      }
      const res = await axios.post(`${API_BASE}/api/interpret`, form)
      setResult(res.data)
    } catch (err) {
      console.error(err)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    runInterpretation('fault_dhi_01')
  }, [])

  return (
    <>
      <header className="hud-topbar">
        <div className="hud-topbar-left">
          <span className="hud-dot amber" />
          <strong className="mono">STRATA-AI</strong>
          <span className="hud-chip">SEISMIC INTERPRETATION HUD</span>
          {result?.source_name && <span className="hud-chip">{result.source_name}</span>}
        </div>
        <div className="hud-topbar-right">
          {result?.summary && (
            <span
              className={`hud-chip ${
                result.summary.trap_prospectivity === 'HIGH'
                  ? 'success'
                  : result.summary.trap_prospectivity === 'MODERATE'
                  ? 'warning'
                  : 'danger'
              }`}
            >
              PROSPECTIVITY: {result.summary.trap_prospectivity}
            </span>
          )}
          <span className="mono" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <span className={`hud-dot ${apiOnline ? 'green' : 'red'}`} />
            {apiOnline ? 'API LIVE' : 'OFFLINE'}
          </span>
        </div>
      </header>

      <div className="hud-shell">
        <aside className="hud-sidebar">
          <div>
            <div style={{ paddingBottom: 16, borderBottom: '1px solid var(--border)', marginBottom: 16 }}>
              <div className="mono" style={{ fontSize: 10, color: 'var(--amber)', fontWeight: 700 }}>
                SURFACE 01
              </div>
              <div className="sidebar-title">STRATA-AI<br />SEISMIC<br />STUDIO</div>
            </div>

            <button
              type="button"
              className={`sidebar-nav-item ${tab === 'studio' ? 'active' : ''}`}
              onClick={() => setTab('studio')}
            >
              <span style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <Layers size={15} /> Interpretation Studio
              </span>
              <span className="mono" style={{ fontSize: 11 }}>01</span>
            </button>

            <button
              type="button"
              className={`sidebar-nav-item ${tab === 'validation' ? 'active' : ''}`}
              onClick={() => setTab('validation')}
            >
              <span style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <ShieldCheck size={15} /> Model Validation
              </span>
              <span className="mono" style={{ fontSize: 11 }}>02</span>
            </button>
          </div>

          <div className="mono" style={{ fontSize: 10, color: 'var(--text-muted)' }}>
            U-NET MULTI-TASK · FAULTS / HORIZONS / DHI
          </div>
        </aside>

        <main className="hud-main">
          {tab === 'studio' && (
            <>
              <div className="module-header">
                <div>
                  <span className="hud-chip">MULTI-TASK 2D U-NET · MODULE SEC-01</span>
                  <h1 className="module-title">Seismic Interpretation Studio</h1>
                </div>
                <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
                  <select
                    className="btn"
                    value={selectedSample}
                    onChange={(e) => {
                      setSelectedSample(e.target.value)
                      setFile(null)
                      runInterpretation(e.target.value)
                    }}
                  >
                    {samples.map((s) => (
                      <option key={s.id} value={s.id}>{s.name}</option>
                    ))}
                  </select>

                  <label className="btn">
                    <Upload size={14} />
                    {file ? file.name : 'Upload SEG-Y / PNG'}
                    <input
                      type="file"
                      accept=".sgy,.segy,image/*"
                      style={{ display: 'none' }}
                      onChange={(e) => setFile(e.target.files?.[0] || null)}
                    />
                  </label>

                  <button
                    type="button"
                    className="btn btn-primary"
                    onClick={() => runInterpretation()}
                    disabled={loading}
                  >
                    <Play size={14} />
                    {loading ? 'Interpreting…' : 'Run AI Interpretation'}
                  </button>
                </div>
              </div>

              {result && (
                <div className="grid-2" style={{ alignItems: 'start' }}>
                  <div className="hud-card">
                    <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 10, flexWrap: 'wrap', gap: 8 }}>
                      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                        <label className="hud-chip" style={{ cursor: 'pointer', display: 'flex', alignItems: 'center', gap: 5 }}>
                          <input type="checkbox" checked={showFaults} onChange={(e) => setShowFaults(e.target.checked)} />
                          <span className="hud-dot" style={{ background: '#dc2626' }} /> Faults
                        </label>
                        <label className="hud-chip" style={{ cursor: 'pointer', display: 'flex', alignItems: 'center', gap: 5 }}>
                          <input type="checkbox" checked={showHorizons} onChange={(e) => setShowHorizons(e.target.checked)} />
                          <span className="hud-dot" style={{ background: '#2563eb' }} /> Horizons
                        </label>
                        <label className="hud-chip" style={{ cursor: 'pointer', display: 'flex', alignItems: 'center', gap: 5 }}>
                          <input type="checkbox" checked={showDhi} onChange={(e) => setShowDhi(e.target.checked)} />
                          <span className="hud-dot" style={{ background: '#d97706' }} /> DHI Bright Spots
                        </label>
                      </div>
                      <div className="mono" style={{ fontSize: 11, display: 'flex', alignItems: 'center', gap: 6 }}>
                        OPACITY
                        <input
                          type="range"
                          min="0.1"
                          max="1"
                          step="0.05"
                          value={opacity}
                          onChange={(e) => setOpacity(Number(e.target.value))}
                        />
                      </div>
                    </div>

                    <div className="seismic-canvas-wrap">
                      <img src={result.base_image} alt="Seismic Section" className="seismic-layer" />
                      {showHorizons && (
                        <img src={result.overlays.horizons} alt="Horizons" className="seismic-layer" style={{ opacity }} />
                      )}
                      {showFaults && (
                        <img src={result.overlays.faults} alt="Faults" className="seismic-layer" style={{ opacity }} />
                      )}
                      {showDhi && (
                        <img src={result.overlays.dhi} alt="DHI" className="seismic-layer" style={{ opacity }} />
                      )}
                    </div>
                  </div>

                  <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
                    <div className="grid-3">
                      <div className="hud-card">
                        <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>FAULT DENSITY</div>
                        <div className="mono" style={{ fontSize: 22, fontWeight: 800, color: 'var(--red)' }}>
                          {result.summary.fault_coverage_pct}%
                        </div>
                      </div>
                      <div className="hud-card">
                        <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>HORIZONS</div>
                        <div className="mono" style={{ fontSize: 22, fontWeight: 800, color: 'var(--blue)' }}>
                          {result.summary.horizon_continuity_pct}%
                        </div>
                      </div>
                      <div className="hud-card">
                        <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>DHI ANOMALY</div>
                        <div className="mono" style={{ fontSize: 22, fontWeight: 800, color: 'var(--amber)' }}>
                          {result.summary.dhi_anomaly_pct}%
                        </div>
                      </div>
                    </div>

                    <div className="hud-card">
                      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 10 }}>
                        <strong style={{ fontSize: 14, display: 'flex', alignItems: 'center', gap: 6 }}>
                          <Activity size={15} /> RMS Amplitude Depth Profile
                        </strong>
                        <span className="hud-chip">MAX ENVELOPE: {result.summary.max_envelope}</span>
                      </div>
                      <div style={{ width: '100%', height: 220 }}>
                        <ResponsiveContainer>
                          <AreaChart data={result.rms_profile}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#e4e1d8" />
                            <XAxis dataKey="depth_idx" tick={{ fontSize: 11 }} />
                            <YAxis tick={{ fontSize: 11 }} />
                            <Tooltip />
                            <Area type="monotone" dataKey="rms_amplitude" stroke="#14171a" fill="#fde68a" />
                          </AreaChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </>
          )}

          {tab === 'validation' && (
            <>
              <div className="module-header">
                <div>
                  <span className="hud-chip">HELD-OUT BENCHMARK · MODULE SEC-02</span>
                  <h1 className="module-title">Model Validation Metrics</h1>
                </div>
              </div>
              {metrics ? (
                <div className="grid-3">
                  {Object.entries(metrics.heads || {}).map(([head, m]) => (
                    <div className="hud-card" key={head}>
                      <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                        SEGMENTATION HEAD
                      </div>
                      <h3 style={{ fontSize: 18, marginBottom: 12 }}>{head.replaceAll('_', ' ').toUpperCase()}</h3>
                      <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                          <span className="mono" style={{ fontSize: 12 }}>IoU Score</span>
                          <strong>{(m.iou * 100).toFixed(1)}%</strong>
                        </div>
                        <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                          <span className="mono" style={{ fontSize: 12 }}>Dice / F1</span>
                          <strong>{(m.dice_f1 * 100).toFixed(1)}%</strong>
                        </div>
                        <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                          <span className="mono" style={{ fontSize: 12 }}>Pixel Accuracy</span>
                          <strong>{(m.pixel_accuracy * 100).toFixed(1)}%</strong>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="hud-card">Loading validation metrics…</div>
              )}
            </>
          )}
        </main>
      </div>
    </>
  )
}
