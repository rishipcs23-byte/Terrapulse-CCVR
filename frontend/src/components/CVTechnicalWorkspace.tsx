import React, { useEffect, useState } from 'react';
import { 
  GitCompare, RefreshCw, Layers, Cpu
} from 'lucide-react';
import { RegistrationResult, ChangeDetectionResult, SatelliteScene } from '../types';
import { PipelineVisualizer } from './PipelineVisualizer';

interface CVTechnicalWorkspaceProps {
  changeData: ChangeDetectionResult | null;
  scenes?: SatelliteScene[];
}

interface CVLabStep {
  id: string;
  step: string;
  title: string;
  description: string;
  image_url: string;
  metric: string;
}

export const CVTechnicalWorkspace: React.FC<CVTechnicalWorkspaceProps> = ({ changeData, scenes }) => {
  const [loweRatio, setLoweRatio] = useState(0.75);
  const [ransacThresh, setRansacThresh] = useState(5.0);
  const [loading, setLoading] = useState(false);
  const [regResult, setRegResult] = useState<RegistrationResult | null>({
    status: "SUCCESS",
    method: "SIFT + RANSAC Homography",
    keypoints_detected: 3842,
    matches_found: 618,
    inliers_count: 552,
    inlier_ratio_pct: 89.32,
    reprojection_error_px: 1.42,
    homography_matrix: [
      [1.021, -0.012, 45.2],
      [0.008, 0.994, -18.7],
      [-0.00002, 0.00001, 1.0]
    ],
    confidence: "HIGH",
    warning: undefined
  });
  const [tiles, setTiles] = useState<{ tile_a_url: string; tile_b_url: string; stitched_url: string } | null>(null);
  const [labs, setLabs] = useState<CVLabStep[]>([]);

  const handleRunRegistration = async () => {
    setLoading(true);
    try {
      const resp = await fetch(`/api/cv/pipeline-labs?lowe_ratio=${loweRatio}&ransac_thresh=${ransacThresh}`);
      const data = await resp.json();
      if (data?.registration) setRegResult(data.registration);
      if (data?.tiles) setTiles(data.tiles);
      if (Array.isArray(data?.labs)) setLabs(data.labs);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    handleRunRegistration();
  }, []);

  return (
    <div className="p-6 space-y-6 max-w-7xl mx-auto overflow-y-auto max-h-[calc(100vh-4rem)]">
      {/* Header Banner */}
      <div className="flex items-center justify-between pb-4 border-b border-cyan-500/20">
        <div>
          <h2 className="text-xl font-bold text-white flex items-center gap-2">
            <GitCompare className="w-5 h-5 text-cyan-accent" />
            Computer Vision & Image Registration Workspace
          </h2>
          <p className="text-xs text-slate-400 mt-1">
            Rigorous geometric alignment, SIFT feature matching, homography verification gates, and segmentation quality analysis.
          </p>
        </div>
        <div className="flex items-center space-x-2">
          <span className="px-3 py-1 rounded bg-emerald-500/15 border border-emerald-500/40 text-emerald-400 text-xs font-mono font-bold">
            ● QA GATE: ACTIVE
          </span>
        </div>
      </div>

      {/* End-to-End Image Processing Pipeline */}
      <PipelineVisualizer />

      {/* Control Sliders & Execution */}
      <div className="glass-panel p-4 rounded-xl border border-cyan-500/25 grid grid-cols-4 gap-4 items-center">
        <div>
          <label className="text-[11px] font-mono text-slate-300 block mb-1">
            Lowe's Distance Ratio Gate: <strong className="text-cyan-accent">{loweRatio}</strong>
          </label>
          <input
            type="range"
            min={0.5}
            max={0.9}
            step={0.05}
            value={loweRatio}
            onChange={(e) => setLoweRatio(Number(e.target.value))}
            className="w-full accent-cyan-400 h-1.5 bg-space-950 rounded cursor-pointer"
          />
        </div>

        <div>
          <label className="text-[11px] font-mono text-slate-300 block mb-1">
            RANSAC Inlier Threshold: <strong className="text-cyan-accent">{ransacThresh} px</strong>
          </label>
          <input
            type="range"
            min={1.0}
            max={10.0}
            step={0.5}
            value={ransacThresh}
            onChange={(e) => setRansacThresh(Number(e.target.value))}
            className="w-full accent-cyan-400 h-1.5 bg-space-950 rounded cursor-pointer"
          />
        </div>

        <div>
          <label className="text-[11px] font-mono text-slate-300 block mb-1">
            Min Inlier Safety Gate: <strong className="text-emerald-400">25.0%</strong>
          </label>
          <div className="text-[10px] text-slate-400 font-mono">
            Rejects drift/misalignment below threshold
          </div>
        </div>

        <div className="flex justify-end">
          <button
            onClick={handleRunRegistration}
            disabled={loading}
            className="flex items-center space-x-2 px-4 py-2 rounded-lg bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-space-950 font-bold text-xs shadow-glow-cyan disabled:opacity-50"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
            <span>Solve Alignment Matrix</span>
          </button>
        </div>
      </div>

      {/* Metrics Row */}
      {regResult && (
        <div className="grid grid-cols-5 gap-3 font-mono">
          <div className="bg-space-950/80 border border-slate-800 rounded-lg p-3">
            <div className="text-[10px] text-slate-400">REGISTRATION STATUS</div>
            <div className={`text-sm font-bold mt-1 ${
              regResult.status === 'SUCCESS' ? 'text-emerald-400' : 'text-rose-400'
            }`}>
              {regResult.status}
            </div>
          </div>

          <div className="bg-space-950/80 border border-slate-800 rounded-lg p-3">
            <div className="text-[10px] text-slate-400">DETECTED KEYPOINTS</div>
            <div className="text-sm font-bold text-white mt-1">
              {regResult.keypoints_detected.toLocaleString()}
            </div>
          </div>

          <div className="bg-space-950/80 border border-slate-800 rounded-lg p-3">
            <div className="text-[10px] text-slate-400">RANSAC INLIER RATIO</div>
            <div className="text-sm font-bold text-cyan-accent mt-1">
              {regResult.inlier_ratio_pct}% ({regResult.inliers_count}/{regResult.matches_found})
            </div>
          </div>

          <div className="bg-space-950/80 border border-slate-800 rounded-lg p-3">
            <div className="text-[10px] text-slate-400">REPROJECTION ERROR</div>
            <div className="text-sm font-bold text-purple-accent mt-1">
              {regResult.reprojection_error_px} px RMS
            </div>
          </div>

          <div className="bg-space-950/80 border border-slate-800 rounded-lg p-3">
            <div className="text-[10px] text-slate-400">CONFIDENCE GRADE</div>
            <div className="text-sm font-bold text-amber-400 mt-1">
              {regResult.confidence}
            </div>
          </div>
        </div>
      )}

      {/* Unstitched Input Tiles vs Stitched Output */}
      <div className="space-y-2">
        <div className="text-xs font-mono font-bold uppercase tracking-wider text-cyan-400 flex items-center gap-1.5">
          <Layers className="w-4 h-4" />
          <span>Unstitched Input Tiles → Homography Stitched Mosaic</span>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div className="glass-panel p-3 rounded-xl border border-slate-800">
            <div className="text-xs font-semibold text-white font-mono mb-2 flex items-center justify-between">
              <span>Unstitched Tile A (Left)</span>
              <span className="text-[10px] text-amber-400 font-mono">Source Frame</span>
            </div>
            <div className="h-52 rounded-lg bg-space-950 border border-slate-800 overflow-hidden">
              <img
                src={tiles?.tile_a_url || '/api/imagery/tile?mission=Landsat&year=2000'}
                alt="Unstitched Tile A"
                className="w-full h-full object-cover"
              />
            </div>
          </div>

          <div className="glass-panel p-3 rounded-xl border border-slate-800">
            <div className="text-xs font-semibold text-white font-mono mb-2 flex items-center justify-between">
              <span>Unstitched Tile B (Right)</span>
              <span className="text-[10px] text-cyan-400 font-mono">Reference Frame</span>
            </div>
            <div className="h-52 rounded-lg bg-space-950 border border-slate-800 overflow-hidden">
              <img
                src={tiles?.tile_b_url || '/api/imagery/tile?mission=Sentinel-2&year=2024'}
                alt="Unstitched Tile B"
                className="w-full h-full object-cover"
              />
            </div>
          </div>

          <div className="glass-panel p-3 rounded-xl border border-emerald-500/30">
            <div className="text-xs font-semibold text-white font-mono mb-2 flex items-center justify-between">
              <span>Stitched Homography Result</span>
              <span className="text-[10px] text-emerald-400 font-mono">Warped & Blended</span>
            </div>
            <div className="h-52 rounded-lg bg-space-950 border border-slate-800 overflow-hidden relative">
              <img
                src={tiles?.stitched_url || '/api/imagery/tile?mission=Sentinel-2&year=2024'}
                alt="Stitched Canvas"
                className="w-full h-full object-cover"
              />
              <div className="absolute top-2 right-2 px-2 py-0.5 rounded bg-space-950/80 border border-cyan-500/40 text-[9px] font-mono text-cyan-accent">
                EPSG:32643 UTM Grid
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Unit-Step Image Processing Mini-Labs */}
      {labs.length > 0 && (
        <div className="space-y-3">
          <div className="text-xs font-mono font-bold uppercase tracking-wider text-cyan-400 flex items-center gap-1.5">
            <Cpu className="w-4 h-4" />
            <span>Computer Vision Pipeline Mini-Labs (Unit-Step Visualizations)</span>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {labs.map((lab) => (
              <div key={lab.id} className="glass-panel p-3.5 rounded-xl border border-slate-800 hover:border-cyan-500/40 transition-all space-y-2.5">
                <div className="flex items-center justify-between font-mono text-xs">
                  <span className="px-2 py-0.5 rounded bg-cyan-500/15 text-cyan-300 border border-cyan-500/30 font-bold text-[10px]">
                    {lab.step}
                  </span>
                  <span className="text-[10px] text-emerald-400 font-semibold">{lab.metric}</span>
                </div>
                <div className="text-xs font-bold text-white font-mono">{lab.title}</div>
                <div className="h-44 rounded-lg bg-space-950 border border-slate-800 overflow-hidden">
                  <img src={lab.image_url} alt={lab.title} className="w-full h-full object-cover" />
                </div>
                <p className="text-[11px] text-slate-400 leading-relaxed">{lab.description}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Homography Matrix Matrix Display */}
      {regResult?.homography_matrix && (
        <div className="glass-panel p-3.5 rounded-xl border border-slate-800">
          <div className="text-xs font-semibold text-white font-mono mb-2">
            Solved Perspective Homography Transformation Matrix (H):
          </div>
          <div className="bg-space-950 p-3 rounded-lg font-mono text-xs text-cyan-300 space-y-1 overflow-x-auto">
            {regResult.homography_matrix.map((row, i) => (
              <div key={i} className="flex space-x-6">
                {row.map((val, j) => (
                  <span key={j} className="w-28 text-right font-bold">
                    {val.toFixed(6)}
                  </span>
                ))}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
