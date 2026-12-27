import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  GitCompare, Satellite, Cloud, Calendar, Database,
  Sliders, Loader2, ArrowLeftRight, Sparkles, RefreshCw, Move, RotateCcw
} from 'lucide-react';
import { LocationInfo, SatelliteScene } from '../types';

interface SiameseUNetWorkspaceProps {
  location: LocationInfo;
  scenes: SatelliteScene[];
}

interface SiameseUNetResult {
  img_a_url: string;
  img_b_url: string;
  mask_url: string;
  changed_pct: number;
  changed_area_sq_km: number;
  total_area_sq_km: number;
  vegetation_loss_pct: number;
  urban_gain_pct: number;
  mean_change_prob: number;
  model_mode: string;
}

export const SiameseUNetWorkspace: React.FC<SiameseUNetWorkspaceProps> = ({
  location,
  scenes,
}) => {
  // Catalogue Filters
  const [providerFilter, setProviderFilter] = useState<'all' | 'sentinel' | 'landsat'>('all');
  const [yearFilter, setYearFilter] = useState<string>('all');
  const [maxCloudCover, setMaxCloudCover] = useState<number>(35);

  // User-chosen Epoch A (Before) and Epoch B (After) scenes
  const [sceneA, setSceneA] = useState<SatelliteScene | null>(null);
  const [sceneB, setSceneB] = useState<SatelliteScene | null>(null);

  // Siamese U-Net comparison state & interactive sliders
  const [result, setResult] = useState<SiameseUNetResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [maskStrength, setMaskStrength] = useState<number>(75);
  const [overlapSplit, setOverlapSplit] = useState<number>(50);

  // Manual Co-Registration / Pan & Scale State for Left (A) or Right (B) image
  const [moveTarget, setMoveTarget] = useState<'none' | 'A' | 'B'>('A');
  const [offsetA, setOffsetA] = useState<{ x: number; y: number; scale: number }>({ x: 0, y: 0, scale: 1 });
  const [offsetB, setOffsetB] = useState<{ x: number; y: number; scale: number }>({ x: 0, y: 0, scale: 1 });
  const [dragDelta, setDragDelta] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const dragStartRef = useRef<{ x: number; y: number } | null>(null);
  const canvasRef = useRef<HTMLDivElement | null>(null);
  const wheelTimerRef = useRef<number | null>(null);
  const offsetARef = useRef(offsetA);
  const offsetBRef = useRef(offsetB);
  offsetARef.current = offsetA;
  offsetBRef.current = offsetB;

  const availableYears = useMemo(() => {
    return Array.from(new Set(scenes.map(s => s.year))).sort((a, b) => b - a);
  }, [scenes]);

  const filteredScenes = useMemo(() => {
    return scenes.filter((scene) => {
      const m = scene.mission.toLowerCase();
      if (providerFilter === 'landsat' && !m.includes('landsat')) return false;
      if (providerFilter === 'sentinel' && !m.includes('sentinel')) return false;
      if (yearFilter !== 'all' && String(scene.year) !== yearFilter) return false;
      if (scene.cloud_cover > maxCloudCover) return false;
      return true;
    });
  }, [scenes, providerFilter, yearFilter, maxCloudCover]);

  // Initialize Epoch A (older) and Epoch B (newer) when location scenes load
  useEffect(() => {
    if (scenes.length >= 2) {
      const sortedAsc = [...scenes].sort((a, b) => a.acquisition_date.localeCompare(b.acquisition_date));
      setSceneA(sortedAsc[0]);
      setSceneB(sortedAsc[sortedAsc.length - 1]);
    } else if (scenes.length === 1) {
      setSceneA(scenes[0]);
      setSceneB(scenes[0]);
    } else {
      setSceneA(null);
      setSceneB(null);
    }
    setYearFilter('all');
  }, [location.id, scenes]);

  const runSiameseComparison = (
    ovA = offsetA,
    ovB = offsetB
  ) => {
    if (!sceneA || !sceneB) return;
    setLoading(true);
    const params = new URLSearchParams({
      year_a: String(sceneA.year),
      year_b: String(sceneB.year),
      loc: location.id,
      scene_a_id: sceneA.id,
      scene_b_id: sceneB.id,
      offset_ax: String(Math.round(ovA.x)),
      offset_ay: String(Math.round(ovA.y)),
      offset_bx: String(Math.round(ovB.x)),
      offset_by: String(Math.round(ovB.y)),
      scale_a: String(ovA.scale),
      scale_b: String(ovB.scale),
    });
    if (sceneA.thumbnail_url?.startsWith('http')) params.set('source_a_url', sceneA.thumbnail_url);
    if (sceneB.thumbnail_url?.startsWith('http')) params.set('source_b_url', sceneB.thumbnail_url);
    if (location.bbox) params.set('bbox', location.bbox.join(','));

    fetch(`/api/analysis/siamese-unet?${params.toString()}`)
      .then(res => res.json())
      .then((data: SiameseUNetResult) => {
        if (data && data.mask_url) {
          setResult(data);
        }
      })
      .catch(err => console.warn('Siamese U-Net comparison failed:', err))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    setOffsetA({ x: 0, y: 0, scale: 1 });
    setOffsetB({ x: 0, y: 0, scale: 1 });
    runSiameseComparison({ x: 0, y: 0, scale: 1 }, { x: 0, y: 0, scale: 1 });
  }, [sceneA?.id, sceneB?.id, location.id]);

  const handleResetAlignment = () => {
    const zero = { x: 0, y: 0, scale: 1 };
    setOffsetA(zero);
    setOffsetB(zero);
    setDragDelta({ x: 0, y: 0 });
    runSiameseComparison(zero, zero);
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    if (moveTarget === 'none') return;
    dragStartRef.current = { x: e.clientX, y: e.clientY };
    setDragDelta({ x: 0, y: 0 });
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!dragStartRef.current || moveTarget === 'none') return;
    setDragDelta({
      x: e.clientX - dragStartRef.current.x,
      y: e.clientY - dragStartRef.current.y,
    });
  };

  const handleMouseUp = () => {
    if (!dragStartRef.current || moveTarget === 'none') return;
    const dx = dragDelta.x;
    const dy = dragDelta.y;
    dragStartRef.current = null;
    setDragDelta({ x: 0, y: 0 });
    if (Math.abs(dx) < 2 && Math.abs(dy) < 2) return;

    if (moveTarget === 'A') {
      const nextA = { ...offsetA, x: offsetA.x + dx, y: offsetA.y + dy };
      setOffsetA(nextA);
      runSiameseComparison(nextA, offsetB);
    } else {
      const nextB = { ...offsetB, x: offsetB.x + dx, y: offsetB.y + dy };
      setOffsetB(nextB);
      runSiameseComparison(offsetA, nextB);
    }
  };

  // Mouse-wheel zoom on either side of the curtain bar (clamped 70% - 150%)
  useEffect(() => {
    const el = canvasRef.current;
    if (!el) return;

    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = el.getBoundingClientRect();
      const pct = ((e.clientX - rect.left) / Math.max(1, rect.width)) * 100;
      const step = e.deltaY < 0 ? 0.08 : -0.08;
      const freeScale = (v: number) => Math.round(Math.max(0.05, v) * 100) / 100;

      let nextA = offsetARef.current;
      let nextB = offsetBRef.current;

      if (pct < overlapSplit) {
        nextA = { ...nextA, scale: freeScale(nextA.scale + step) };
        setOffsetA(nextA);
      } else {
        nextB = { ...nextB, scale: freeScale(nextB.scale + step) };
        setOffsetB(nextB);
      }

      if (wheelTimerRef.current) window.clearTimeout(wheelTimerRef.current);
      wheelTimerRef.current = window.setTimeout(() => {
        runSiameseComparison(nextA, nextB);
      }, 250);
    };

    el.addEventListener('wheel', onWheel, { passive: false });
    return () => {
      el.removeEventListener('wheel', onWheel);
      if (wheelTimerRef.current) window.clearTimeout(wheelTimerRef.current);
    };
  }, [overlapSplit, sceneA?.id, sceneB?.id, location.id]);

  return (
    <div className="flex-1 flex flex-col h-full overflow-y-auto p-6 max-w-7xl mx-auto space-y-5">
      {/* 1. Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-cyan-500/20">
        <div>
          <h2 className="text-xl font-bold text-white flex items-center gap-2 font-mono">
            <GitCompare className="w-5 h-5 text-cyan-400" />
            <span>Siamese U-Net Multi-Temporal Change Lab</span>
          </h2>
          <p className="text-xs text-slate-400 mt-1">
            Browse Sentinel-2 & Landsat scenes for <strong className="text-white">{location.name}</strong>, pick any two timestamps, and run pixel-by-pixel Siamese U-Net overlap comparison.
          </p>
        </div>

        <button
          onClick={() => runSiameseComparison()}
          disabled={loading || !sceneA || !sceneB}
          className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-gradient-to-r from-cyan-600 to-blue-600 hover:from-cyan-500 hover:to-blue-500 text-white text-xs font-mono font-bold shadow disabled:opacity-50"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
          <span>Run Siamese U-Net</span>
        </button>
      </div>

      {/* 2. Dropdown & Provider Filters (matching Workspace 2) */}
      <div className="grid grid-cols-1 md:grid-cols-12 gap-4 p-4 rounded-xl bg-[#070e24]/80 border border-cyan-500/20">
        <div className="md:col-span-4 space-y-1">
          <label className="text-[10px] font-mono uppercase text-slate-400 flex items-center gap-1.5">
            <Database className="w-3.5 h-3.5 text-cyan-400" />
            <span>Satellite Mission Filter</span>
          </label>
          <select
            value={providerFilter}
            onChange={(e) => setProviderFilter(e.target.value as any)}
            className="w-full bg-[#030612] border border-slate-800 rounded-lg px-3 py-1.5 text-xs font-mono text-white focus:outline-none focus:border-cyan-400"
          >
            <option value="all">All Missions (Sentinel-2 + Landsat)</option>
            <option value="sentinel">Sentinel-2 (10m ESA)</option>
            <option value="landsat">Landsat 5-9 (30m USGS)</option>
          </select>
        </div>

        <div className="md:col-span-3 space-y-1">
          <label className="text-[10px] font-mono uppercase text-slate-400 flex items-center gap-1.5">
            <Calendar className="w-3.5 h-3.5 text-cyan-400" />
            <span>Epoch / Year Filter</span>
          </label>
          <select
            value={yearFilter}
            onChange={(e) => setYearFilter(e.target.value)}
            className="w-full bg-[#030612] border border-slate-800 rounded-lg px-3 py-1.5 text-xs font-mono text-white focus:outline-none focus:border-cyan-400"
          >
            <option value="all">All Epochs ({availableYears.length})</option>
            {availableYears.map(yr => (
              <option key={yr} value={String(yr)}>Epoch {yr}</option>
            ))}
          </select>
        </div>

        <div className="md:col-span-3 space-y-1">
          <div className="flex justify-between text-[10px] font-mono text-slate-400 uppercase">
            <span className="flex items-center gap-1"><Cloud className="w-3.5 h-3.5 text-cyan-400" /> Max Cloud Cover</span>
            <span className="text-cyan-300 font-bold">{maxCloudCover}%</span>
          </div>
          <input
            type="range"
            min={0}
            max={50}
            step={5}
            value={maxCloudCover}
            onChange={(e) => setMaxCloudCover(Number(e.target.value))}
            className="w-full accent-cyan-400 cursor-pointer mt-2"
          />
        </div>

        <div className="md:col-span-2 flex flex-col justify-center items-end font-mono">
          <span className="text-[10px] text-slate-400 uppercase">Catalogue</span>
          <span className="text-lg font-bold text-cyan-300">{filteredScenes.length} / {scenes.length}</span>
        </div>
      </div>

      {/* 3. Main Split: Catalogue (Left 5 cols) + Siamese U-Net Pixel Overlap Comparison (Right 7 cols) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Left: Scrollable Satellite Catalogue */}
        <div className="lg:col-span-5 flex flex-col space-y-2.5 max-h-[640px]">
          <div className="text-xs font-mono font-bold uppercase tracking-wider text-cyan-400 flex items-center justify-between">
            <span className="flex items-center gap-1.5">
              <Satellite className="w-4 h-4" />
              <span>Available Satellite Catalogue</span>
            </span>
            <span className="text-[10px] text-slate-400 font-normal">Pick Epoch A & Epoch B</span>
          </div>

          <div className="overflow-y-auto pr-1 space-y-2.5">
            {filteredScenes.map((scene) => {
              const isA = sceneA?.id === scene.id;
              const isB = sceneB?.id === scene.id;
              return (
                <div
                  key={scene.id}
                  className={`p-2.5 rounded-xl border transition-all bg-[#070e24]/80 flex gap-3 ${
                    isA || isB ? 'border-cyan-400/70 ring-1 ring-cyan-500/20' : 'border-slate-800/80 hover:border-slate-700'
                  }`}
                >
                  <div className="w-24 h-20 rounded-lg overflow-hidden bg-[#030612] border border-slate-800 shrink-0">
                    <img src={scene.thumbnail_url} alt={scene.id} className="w-full h-full object-cover" />
                  </div>
                  <div className="flex-1 min-w-0 flex flex-col justify-between">
                    <div>
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-bold text-white font-mono truncate">{scene.mission} ({scene.year})</span>
                        <span className="text-[10px] font-mono text-slate-400 shrink-0">{scene.cloud_cover}% cloud</span>
                      </div>
                      <div className="text-[10px] font-mono text-slate-400 truncate" title={scene.id}>
                        {scene.acquisition_date.split(' ')[0]} • {scene.id}
                      </div>
                    </div>
                    <div className="flex items-center gap-1.5 mt-1.5">
                      <button
                        type="button"
                        onClick={() => setSceneA(scene)}
                        className={`px-2 py-1 rounded text-[10px] font-mono font-bold transition-all ${
                          isA
                            ? 'bg-cyan-500 text-slate-950'
                            : 'bg-cyan-500/15 text-cyan-300 border border-cyan-500/30 hover:bg-cyan-500/30'
                        }`}
                      >
                        {isA ? '✓ Epoch A' : 'Set Epoch A'}
                      </button>
                      <button
                        type="button"
                        onClick={() => setSceneB(scene)}
                        className={`px-2 py-1 rounded text-[10px] font-mono font-bold transition-all ${
                          isB
                            ? 'bg-emerald-500 text-slate-950'
                            : 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 hover:bg-emerald-500/30'
                        }`}
                      >
                        {isB ? '✓ Epoch B' : 'Set Epoch B'}
                      </button>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Right: Siamese U-Net Pixel-by-Pixel Overlap Comparison */}
        <div className="lg:col-span-7 space-y-4">
          {/* Metrics Bar */}
          {result && (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono">
              <div className="p-3 rounded-xl bg-[#070e24]/80 border border-slate-800">
                <div className="text-[10px] text-slate-400 uppercase">Changed Pixels</div>
                <div className="text-base font-bold text-rose-400 mt-0.5">{result.changed_pct}%</div>
              </div>
              <div className="p-3 rounded-xl bg-[#070e24]/80 border border-slate-800">
                <div className="text-[10px] text-slate-400 uppercase">Changed Area</div>
                <div className="text-base font-bold text-white mt-0.5">{result.changed_area_sq_km} km²</div>
              </div>
              <div className="p-3 rounded-xl bg-[#070e24]/80 border border-slate-800">
                <div className="text-[10px] text-slate-400 uppercase">Urban Gain</div>
                <div className="text-base font-bold text-amber-400 mt-0.5">+{result.urban_gain_pct}%</div>
              </div>
              <div className="p-3 rounded-xl bg-[#070e24]/80 border border-slate-800">
                <div className="text-[10px] text-slate-400 uppercase">Canopy Loss</div>
                <div className="text-base font-bold text-emerald-400 mt-0.5">-{result.vegetation_loss_pct}%</div>
              </div>
            </div>
          )}

          {/* Pixel-by-Pixel Overlap Canvas with Siamese U-Net Mask */}
          <div className="p-4 rounded-xl bg-[#070e24]/80 border border-cyan-500/25 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
              <span className="font-bold text-cyan-400 uppercase flex items-center gap-1.5">
                <Sparkles className="w-4 h-4" />
                <span>Siamese U-Net Pixel Overlap & Change Mask</span>
                {loading && <Loader2 className="w-3.5 h-3.5 animate-spin text-cyan-300" />}
              </span>

              {/* Dynamic Drag Target Selector */}
              <div className="flex items-center gap-1 bg-[#030612] p-1 rounded-lg border border-slate-800 text-[10px]">
                <Move className="w-3 h-3 text-cyan-400 mx-1" />
                <button
                  type="button"
                  onClick={() => setMoveTarget('A')}
                  className={`px-2 py-0.5 rounded font-bold transition-all ${
                    moveTarget === 'A' ? 'bg-cyan-500 text-slate-950' : 'text-slate-400 hover:text-white'
                  }`}
                >
                  Move Left (A)
                </button>
                <button
                  type="button"
                  onClick={() => setMoveTarget('B')}
                  className={`px-2 py-0.5 rounded font-bold transition-all ${
                    moveTarget === 'B' ? 'bg-emerald-500 text-slate-950' : 'text-slate-400 hover:text-white'
                  }`}
                >
                  Move Right (B)
                </button>
                <button
                  type="button"
                  onClick={() => setMoveTarget('none')}
                  className={`px-2 py-0.5 rounded font-bold transition-all ${
                    moveTarget === 'none' ? 'bg-slate-600 text-white' : 'text-slate-400 hover:text-white'
                  }`}
                >
                  Lock
                </button>
                <button
                  type="button"
                  onClick={handleResetAlignment}
                  title="Reset spatial alignment"
                  className="px-1.5 py-0.5 rounded text-slate-400 hover:text-amber-300"
                >
                  <RotateCcw className="w-3 h-3" />
                </button>
              </div>
            </div>

            <div
              ref={canvasRef}
              onMouseDown={handleMouseDown}
              onMouseMove={handleMouseMove}
              onMouseUp={handleMouseUp}
              onMouseLeave={handleMouseUp}
              className={`relative h-80 w-full rounded-xl overflow-hidden bg-[#030612] border border-slate-800 select-none ${
                moveTarget !== 'none' ? 'cursor-grab active:cursor-grabbing' : 'cursor-default'
              }`}
            >
              {/* Base Layer: Epoch B (After) */}
              {result?.img_b_url && (
                <img
                  src={result.img_b_url}
                  alt="Epoch B"
                  draggable={false}
                  className="absolute inset-0 w-full h-full object-cover"
                  style={{
                    transform: moveTarget === 'B' ? `translate(${dragDelta.x}px, ${dragDelta.y}px)` : undefined,
                  }}
                />
              )}

              {/* Curtain Layer: Epoch A (Before) */}
              {result?.img_a_url && (
                <div
                  className="absolute inset-0 pointer-events-none"
                  style={{ clipPath: `inset(0 ${100 - overlapSplit}% 0 0)` }}
                >
                  <img
                    src={result.img_a_url}
                    alt="Epoch A"
                    draggable={false}
                    className="absolute inset-0 w-full h-full object-cover"
                    style={{
                      transform: moveTarget === 'A' ? `translate(${dragDelta.x}px, ${dragDelta.y}px)` : undefined,
                    }}
                  />
                </div>
              )}

              {/* Siamese U-Net Change Mask Overlay (Adjustable Color Strength) */}
              {result?.mask_url && (
                <img
                  src={result.mask_url}
                  alt="Siamese U-Net Change Mask"
                  draggable={false}
                  className="absolute inset-0 w-full h-full object-cover pointer-events-none transition-opacity"
                  style={{ opacity: maskStrength / 100 }}
                />
              )}

              {/* Split Line */}
              <div
                className="absolute top-0 bottom-0 w-0.5 bg-cyan-400 shadow-[0_0_10px_rgba(6,182,212,0.8)] z-10 pointer-events-none"
                style={{ left: `${overlapSplit}%` }}
              >
                <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-6 h-6 rounded-full bg-cyan-400 text-slate-950 flex items-center justify-center shadow border border-white">
                  <ArrowLeftRight className="w-3 h-3" />
                </div>
              </div>

              {/* Epoch Labels */}
              <div className="absolute top-2.5 left-2.5 px-2 py-0.5 rounded bg-[#040816]/90 border border-cyan-500/40 text-[10px] font-mono text-cyan-300 z-20 pointer-events-none">
                A: {sceneA ? `${sceneA.mission} (${sceneA.year})` : '—'} • {Math.round(offsetA.scale * 100)}%
              </div>
              <div className="absolute top-2.5 right-2.5 px-2 py-0.5 rounded bg-[#040816]/90 border border-emerald-500/40 text-[10px] font-mono text-emerald-300 z-20 pointer-events-none">
                B: {sceneB ? `${sceneB.mission} (${sceneB.year})` : '—'} • {Math.round(offsetB.scale * 100)}%
              </div>
              <div className="absolute bottom-2 left-1/2 -translate-x-1/2 px-2.5 py-0.5 rounded bg-[#040816]/85 border border-cyan-500/30 text-[10px] font-mono text-slate-300 z-20 pointer-events-none whitespace-nowrap">
                {moveTarget !== 'none' ? `Drag to pan ${moveTarget} • ` : ''}Scroll on left/right of curtain for free-zoom
              </div>
            </div>

            {/* Sliders: Mask Strength + Curtain Split + Scale A + Scale B */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 pt-1">
              <div className="p-2.5 rounded-lg bg-[#030612] border border-rose-500/30 space-y-1">
                <div className="flex justify-between text-[11px] font-mono">
                  <span className="text-rose-300 font-bold flex items-center gap-1">
                    <Sliders className="w-3 h-3" /> Mask Strength
                  </span>
                  <span className="text-white font-bold">{maskStrength}%</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={100}
                  value={maskStrength}
                  onChange={(e) => setMaskStrength(Number(e.target.value))}
                  className="w-full accent-rose-500 cursor-pointer"
                />
              </div>

              <div className="p-2.5 rounded-lg bg-[#030612] border border-cyan-500/30 space-y-1">
                <div className="flex justify-between text-[11px] font-mono">
                  <span className="text-cyan-300 font-bold flex items-center gap-1">
                    <ArrowLeftRight className="w-3 h-3" /> Curtain Split
                  </span>
                  <span className="text-white font-bold">{overlapSplit}%</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={100}
                  value={overlapSplit}
                  onChange={(e) => setOverlapSplit(Number(e.target.value))}
                  className="w-full accent-cyan-400 cursor-pointer"
                />
              </div>

              <div className="p-2.5 rounded-lg bg-[#030612] border border-cyan-500/30 space-y-1">
                <div className="flex justify-between text-[11px] font-mono">
                  <span className="text-cyan-300 font-bold">Zoom Left (A)</span>
                  <span className="text-white font-bold">{Math.round(offsetA.scale * 100)}%</span>
                </div>
                <input
                  type="range"
                  min={10}
                  max={500}
                  value={Math.min(500, Math.max(10, Math.round(offsetA.scale * 100)))}
                  onChange={(e) => {
                    const nextA = { ...offsetA, scale: Number(e.target.value) / 100 };
                    setOffsetA(nextA);
                    runSiameseComparison(nextA, offsetB);
                  }}
                  className="w-full accent-cyan-400 cursor-pointer"
                />
              </div>

              <div className="p-2.5 rounded-lg bg-[#030612] border border-emerald-500/30 space-y-1">
                <div className="flex justify-between text-[11px] font-mono">
                  <span className="text-emerald-300 font-bold">Zoom Right (B)</span>
                  <span className="text-white font-bold">{Math.round(offsetB.scale * 100)}%</span>
                </div>
                <input
                  type="range"
                  min={10}
                  max={500}
                  value={Math.min(500, Math.max(10, Math.round(offsetB.scale * 100)))}
                  onChange={(e) => {
                    const nextB = { ...offsetB, scale: Number(e.target.value) / 100 };
                    setOffsetB(nextB);
                    runSiameseComparison(offsetA, nextB);
                  }}
                  className="w-full accent-emerald-400 cursor-pointer"
                />
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
