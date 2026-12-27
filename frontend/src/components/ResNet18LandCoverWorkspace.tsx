import React, { useEffect, useState } from 'react';
import { Cpu, Layers, Loader2, PieChart, RefreshCw, Sparkles } from 'lucide-react';
import { LocationInfo, SatelliteScene } from '../types';

interface ResNet18LandCoverWorkspaceProps {
  location: LocationInfo;
  scenes: SatelliteScene[];
  selectedScene?: SatelliteScene | null;
  selectedYear: number;
}

interface EuroSATClassStat {
  id: number;
  name: string;
  label: string;
  hex_color: string;
  description: string;
  pixel_count: number;
  percentage: number;
  area_sq_km: number;
}

interface ResNet18Response {
  original_url: string;
  segmented_url: string;
  total_pixels: number;
  total_area_km2: number;
  dominant_class: string;
  dominant_pct: number;
  model_info: {
    backbone: string;
    weights_mode: string;
    patches_evaluated: number;
    patch_confidence_pct: number;
  };
  classes: EuroSATClassStat[];
}

export const ResNet18LandCoverWorkspace: React.FC<ResNet18LandCoverWorkspaceProps> = ({
  location,
  scenes,
  selectedScene,
  selectedYear,
}) => {
  const activeScene = selectedScene || scenes.find(s => s.year === selectedYear) || scenes[0];
  const sceneYear = activeScene?.year || selectedYear;
  const sceneSourceUrl = activeScene?.thumbnail_url && activeScene.thumbnail_url.startsWith('http')
    ? activeScene.thumbnail_url
    : '';
  const bboxParam = (activeScene?.bbox || location.bbox)?.join(',') || '';

  const [result, setResult] = useState<ResNet18Response | null>(null);
  const [loading, setLoading] = useState(false);
  const [overlayOpacity, setOverlayOpacity] = useState(100);

  const runClassification = () => {
    setLoading(true);
    const params = new URLSearchParams({
      year: String(sceneYear),
      loc: location.id,
    });
    if (activeScene?.id) params.set('scene_id', activeScene.id);
    if (sceneSourceUrl) params.set('source_url', sceneSourceUrl);
    if (bboxParam) params.set('bbox', bboxParam);

    fetch(`/api/analysis/resnet18-10class?${params.toString()}`)
      .then(res => res.json())
      .then((data: ResNet18Response) => {
        if (data && Array.isArray(data.classes)) {
          setResult(data);
        }
      })
      .catch(err => console.warn('ResNet-18 classification failed:', err))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    runClassification();
  }, [sceneYear, location.id, activeScene?.id, sceneSourceUrl, bboxParam]);

  return (
    <div className="flex-1 flex flex-col h-full overflow-y-auto p-6 max-w-7xl mx-auto space-y-6">
      {/* 1. Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-cyan-500/20">
        <div>
          <h2 className="text-xl font-bold text-white flex items-center gap-2 font-mono">
            <Cpu className="w-5 h-5 text-cyan-400" />
            <span>ResNet-18 10-Class EuroSAT Pixel Segmentation</span>
          </h2>
          <p className="text-xs text-slate-400 mt-1">
            Segregates the active observation from Workspace 2 into all 10 EuroSAT land-cover classes for {location.name}.
          </p>
        </div>

        <div className="flex items-center space-x-3">
          <div className="flex items-center space-x-2 text-xs font-mono bg-space-950 px-3 py-1.5 rounded-lg border border-slate-800 text-slate-300">
            <span className="text-slate-400">ACTIVE SCENE:</span>
            <strong className="text-emerald-400 truncate max-w-[200px]" title={activeScene?.id}>
              {activeScene?.id || `${location.id}_${sceneYear}`}
            </strong>
          </div>
          <button
            onClick={runClassification}
            disabled={loading}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-mono font-bold transition-colors disabled:opacity-50"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
            <span>Re-Run ResNet-18</span>
          </button>
        </div>
      </div>

      {/* 2. Model Summary KPI Strip */}
      {result && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 font-mono">
          <div className="p-3.5 rounded-xl bg-[#070e24]/80 border border-slate-800">
            <div className="text-[10px] text-slate-400 uppercase">Dominant Land Cover</div>
            <div className="text-base font-bold text-cyan-300 mt-1">
              {result.dominant_class} ({result.dominant_pct}%)
            </div>
          </div>
          <div className="p-3.5 rounded-xl bg-[#070e24]/80 border border-slate-800">
            <div className="text-[10px] text-slate-400 uppercase">Pixels Segregated</div>
            <div className="text-base font-bold text-white mt-1">
              {result.total_pixels.toLocaleString()} px
            </div>
          </div>
          <div className="p-3.5 rounded-xl bg-[#070e24]/80 border border-slate-800">
            <div className="text-[10px] text-slate-400 uppercase">Total Area Assessed</div>
            <div className="text-base font-bold text-emerald-400 mt-1">
              {result.total_area_km2.toFixed(1)} km²
            </div>
          </div>
          <div className="p-3.5 rounded-xl bg-[#070e24]/80 border border-slate-800">
            <div className="text-[10px] text-slate-400 uppercase">Model Backbone</div>
            <div className="text-xs font-bold text-amber-300 mt-1 truncate" title={result.model_info.weights_mode}>
              {result.model_info.backbone}
            </div>
          </div>
        </div>
      )}

      {/* 3. Side-by-Side Visual Comparison + 10-Class Legend Index */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left: Original vs Segmented Raster */}
        <div className="lg:col-span-7 space-y-4">
          <div className="p-4 rounded-xl bg-[#070e24]/80 border border-cyan-500/25 space-y-3">
            <div className="flex items-center justify-between text-xs font-mono">
              <span className="font-bold text-cyan-400 uppercase flex items-center gap-1.5">
                <Layers className="w-4 h-4" />
                <span>ResNet-18 10-Class Segmented Output</span>
                {loading && <Loader2 className="w-3.5 h-3.5 animate-spin text-cyan-300" />}
              </span>
              <div className="flex items-center gap-2 text-[10px] text-slate-300">
                <span>Mask Opacity: {overlayOpacity}%</span>
                <input
                  type="range"
                  min={0}
                  max={100}
                  value={overlayOpacity}
                  onChange={(e) => setOverlayOpacity(Number(e.target.value))}
                  className="w-24 accent-cyan-400 cursor-pointer"
                />
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div className="relative h-72 rounded-xl overflow-hidden bg-[#030612] border border-slate-800">
                {result?.original_url ? (
                  <img src={result.original_url} alt="Active Satellite Observation" className="w-full h-full object-cover" />
                ) : (
                  <div className="w-full h-full flex items-center justify-center text-xs font-mono text-slate-500">
                    Loading active scene...
                  </div>
                )}
                <div className="absolute top-2.5 left-2.5 px-2 py-0.5 rounded bg-[#040816]/90 border border-slate-700 text-[10px] font-mono text-slate-200">
                  Input Observation ({sceneYear})
                </div>
              </div>

              <div className="relative h-72 rounded-xl overflow-hidden bg-[#030612] border border-cyan-500/30">
                {result?.original_url && (
                  <img src={result.original_url} alt="Base" className="absolute inset-0 w-full h-full object-cover" />
                )}
                {result?.segmented_url && (
                  <img
                    src={result.segmented_url}
                    alt="ResNet-18 10-Class Segmented"
                    className="absolute inset-0 w-full h-full object-cover transition-opacity"
                    style={{ opacity: overlayOpacity / 100 }}
                  />
                )}
                <div className="absolute top-2.5 left-2.5 px-2 py-0.5 rounded bg-[#040816]/90 border border-cyan-500/40 text-[10px] font-mono text-cyan-300 flex items-center gap-1">
                  <Sparkles className="w-3 h-3" />
                  <span>10-Class Segmentation</span>
                </div>
              </div>
            </div>
          </div>

          {/* 10-Class Color Legend Index */}
          <div className="p-4 rounded-xl bg-[#070e24]/80 border border-cyan-500/25 space-y-3">
            <div className="text-xs font-mono font-bold uppercase tracking-wider text-cyan-400">
              EuroSAT 10-Class Legend Index
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-5 gap-2.5">
              {(result?.classes || []).map((cls) => (
                <div key={cls.id} className="p-2.5 rounded-lg bg-[#030612] border border-slate-800 space-y-1">
                  <div className="flex items-center justify-between">
                    <span className="w-3 h-3 rounded-sm shrink-0 border border-white/20" style={{ backgroundColor: cls.hex_color }} />
                    <span className="text-[10px] font-mono font-bold text-white">{cls.percentage}%</span>
                  </div>
                  <div className="text-[11px] font-bold text-slate-200 truncate" title={cls.label}>
                    {cls.id}. {cls.label}
                  </div>
                  <div className="text-[9px] font-mono text-slate-400">
                    {cls.area_sq_km} km²
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Right: 10-Class Quantitative Breakdown Table */}
        <div className="lg:col-span-5 p-4 rounded-xl bg-[#070e24]/80 border border-cyan-500/25 space-y-3 flex flex-col justify-between">
          <div>
            <div className="text-xs font-mono font-bold uppercase tracking-wider text-slate-200 flex items-center gap-1.5 mb-3">
              <PieChart className="w-4 h-4 text-cyan-400" />
              <span>10-Class Pixel & Area Distribution</span>
            </div>

            <div className="space-y-2.5">
              {(result?.classes || [])
                .slice()
                .sort((a, b) => b.percentage - a.percentage)
                .map((cls) => (
                  <div key={cls.id} className="space-y-1">
                    <div className="flex items-center justify-between text-xs font-mono">
                      <span className="flex items-center gap-2 text-slate-200">
                        <span className="w-2.5 h-2.5 rounded-full shrink-0" style={{ backgroundColor: cls.hex_color }} />
                        <span>{cls.label}</span>
                      </span>
                      <span className="text-slate-300">
                        <strong className="text-white">{cls.percentage.toFixed(1)}%</strong> ({cls.area_sq_km} km²)
                      </span>
                    </div>
                    <div className="h-1.5 w-full rounded-full bg-[#030612] overflow-hidden border border-slate-800/80">
                      <div
                        className="h-full rounded-full transition-all"
                        style={{ width: `${Math.min(100, cls.percentage)}%`, backgroundColor: cls.hex_color }}
                      />
                    </div>
                  </div>
                ))}
            </div>
          </div>

          {result && (
            <div className="mt-4 p-3 rounded-lg bg-[#030612] border border-slate-800 text-[10px] font-mono text-slate-400 space-y-1">
              <div><strong>Architecture:</strong> {result.model_info.backbone}</div>
              <div><strong>Inference Mode:</strong> {result.model_info.weights_mode}</div>
              <div><strong>Spatial Grid:</strong> {result.model_info.patches_evaluated} patches evaluated</div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
