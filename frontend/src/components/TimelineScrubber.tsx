import React, { useState, useEffect, useMemo } from 'react';
import { Play, Pause } from 'lucide-react';
import { EnvironmentalAnalysis, SatelliteScene } from '../types';

export interface ScrubberTrajectoryPoint {
  year: number;
  urbanPct: number;
  vegetationPct: number;
  waterPct: number;
  ndvi: number;
}

interface TimelineScrubberProps {
  currentYear: number;
  onYearChange: (year: number) => void;
  analysis?: EnvironmentalAnalysis;
  scenes: SatelliteScene[];
  activeTimelineView: 'historical' | 'current' | 'future';
  onViewChange: (view: 'historical' | 'current' | 'future') => void;
  locationId?: string;
  trajectory?: ScrubberTrajectoryPoint[];
}

export const TimelineScrubber: React.FC<TimelineScrubberProps> = ({
  currentYear,
  onYearChange,
  analysis,
  scenes,
  activeTimelineView,
  onViewChange,
  locationId = 'bengaluru',
  trajectory = []
}) => {
  const [isPlaying, setIsPlaying] = useState(false);

  // Dynamically build historical anchor years from real STAC scenes + [2030, 2040, 2050]
  const timelineYears = useMemo(() => {
    const realYears = Array.from(new Set((scenes || []).map(s => s.year))).sort((a, b) => a - b);
    const hist = realYears.length >= 3 ? realYears.slice(-6) : [1985, 1995, 2005, 2015, 2020, 2024];
    return [...hist, 2030, 2040, 2050];
  }, [scenes]);

  const findNearestScene = (year: number): SatelliteScene | undefined => {
    if (!scenes || scenes.length === 0) return undefined;
    const exact = scenes.find(s => s.year === year);
    if (exact) return exact;
    return scenes.reduce((best, curr) =>
      Math.abs(curr.year - year) < Math.abs(best.year - year) ? curr : best
    , scenes[0]);
  };

  const buildTileUrl = (year: number, composite: string = 'true_color'): string => {
    if (year > 2025) {
      const latest = (scenes || [])[0];
      const src = latest?.thumbnail_url && latest.thumbnail_url.startsWith('http')
        ? `&source_url=${encodeURIComponent(latest.thumbnail_url)}`
        : '';
      return `/api/imagery/tile?mission=Forecast&year=${year}&loc=${encodeURIComponent(locationId)}&composite=${composite === 'true_color' ? 'future' : composite}${latest?.id ? `&scene_id=${encodeURIComponent(latest.id)}` : ''}${src}`;
    }
    const match = findNearestScene(year);
    const src = match?.thumbnail_url && match.thumbnail_url.startsWith('http')
      ? `&source_url=${encodeURIComponent(match.thumbnail_url)}`
      : '';
    const mission = match?.mission || (year >= 2018 ? 'Sentinel-2' : 'Landsat');
    return `/api/imagery/tile?mission=${encodeURIComponent(mission)}&year=${year}&loc=${encodeURIComponent(locationId)}&composite=${composite}${match?.id ? `&scene_id=${encodeURIComponent(match.id)}` : ''}${src}`;
  };

  // Helper to find matching real satellite scene thumbnail (or CV-predicted future tile)
  const getSceneThumbnail = (year: number): string => {
    if (year > 2025) {
      return buildTileUrl(year, 'future');
    }
    const match = findNearestScene(year);
    if (match && match.thumbnail_url && match.thumbnail_url.startsWith('http')) {
      return match.thumbnail_url;
    }
    return buildTileUrl(year, 'true_color');
  };

  const getMissionLabel = (year: number): string => {
    if (year > 2025) return 'CV Simulation';
    const match = findNearestScene(year);
    if (match) return `${match.mission} (${match.spatial_resolution_m}m)`;
    if (year >= 2018) return 'Sentinel-2 (10m)';
    if (year >= 2013) return 'Landsat 8 (30m)';
    if (year >= 1999) return 'Landsat 7 (30m)';
    return 'Landsat 5 (30m)';
  };

  const earliestYear = timelineYears[0] || 1985;
  const activeMetrics = trajectory.find(t => t.year === currentYear) || trajectory[trajectory.length - 1];
  const firstMetrics = trajectory[0];
  const vegPct = activeMetrics ? activeMetrics.vegetationPct : (analysis?.vegetation_coverage_pct ?? 26.4);
  const builtPct = activeMetrics ? activeMetrics.urbanPct : (analysis?.built_up_coverage_pct ?? 48.2);
  const waterPct = activeMetrics ? activeMetrics.waterPct : (analysis?.water_coverage_pct ?? 6.7);
  const barrenPct = Math.max(0, Number((100 - vegPct - builtPct - waterPct).toFixed(1)));
  const ndviMean = activeMetrics ? activeMetrics.ndvi : (analysis?.mean_ndvi ?? 0.38);
  const urbanGrowthDelta = (activeMetrics && firstMetrics && firstMetrics.urbanPct > 0)
    ? (((activeMetrics.urbanPct - firstMetrics.urbanPct) / firstMetrics.urbanPct) * 100).toFixed(1)
    : '38.4';

  // Auto-play animation through timeline
  useEffect(() => {
    let interval: any;
    if (isPlaying) {
      interval = setInterval(() => {
        const currIdx = timelineYears.indexOf(currentYear);
        const nextIdx = (currIdx + 1) % timelineYears.length;
        onYearChange(timelineYears[nextIdx]);
      }, 1500);
    }
    return () => clearInterval(interval);
  }, [isPlaying, currentYear]);

  return (
    <div className="glass-panel p-4 rounded-xl border border-cyan-500/20 space-y-3">
      {/* Top View Selector Tabs */}
      <div className="flex items-center justify-between border-b border-slate-800/80 pb-2">
        <div className="flex space-x-2">
          {(['historical', 'current', 'future'] as const).map((view) => (
            <button
              key={view}
              onClick={() => {
                onViewChange(view);
                if (view === 'current') onYearChange(2024);
                if (view === 'historical' && currentYear > 2024) onYearChange(2020);
                if (view === 'future' && currentYear <= 2024) onYearChange(2030);
              }}
              className={`px-3 py-1 rounded-md text-xs font-semibold capitalize transition-all ${
                activeTimelineView === view
                  ? 'bg-cyan-500/20 text-cyan-accent border border-cyan-500/40 shadow-glow-cyan'
                  : 'text-slate-400 hover:text-white'
              }`}
            >
              {view === 'future' ? '🔮 Future Scenarios' : `${view} View`}
            </button>
          ))}
        </div>

        {/* Current Year Badge & Controls */}
        <div className="flex items-center space-x-3">
          <button 
            onClick={() => setIsPlaying(!isPlaying)}
            className="flex items-center space-x-1.5 px-2.5 py-1 rounded bg-space-950 border border-cyan-500/30 text-cyan-accent text-xs font-mono hover:bg-cyan-500/10"
          >
            {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            <span>{isPlaying ? 'PAUSE' : 'TIME-LAPSE'}</span>
          </button>
          <div className="text-xs font-mono font-bold text-white bg-space-950 px-3 py-1 rounded border border-slate-800">
            OBSERVATION: <span className="text-cyan-accent">{currentYear}</span>
          </div>
        </div>
      </div>

      {/* Chronological Observation Strip using REAL Sentinel-2 / Landsat Thumbnails */}
      <div className="grid grid-cols-9 gap-2 overflow-x-auto py-1">
        {timelineYears.map((year) => {
          const isSelected = currentYear === year;
          const isFuture = year > 2024;
          return (
            <div
              key={year}
              onClick={() => onYearChange(year)}
              className={`cursor-pointer rounded-lg p-1.5 transition-all flex flex-col items-center text-center ${
                isSelected
                  ? 'bg-cyan-500/25 border-2 border-cyan-accent shadow-glow-cyan scale-105'
                  : 'bg-space-950/70 border border-slate-800/80 hover:border-slate-600 opacity-80 hover:opacity-100'
              }`}
            >
              <div className="h-12 w-full rounded overflow-hidden bg-space-900 mb-1 border border-slate-800 relative">
                <img 
                  src={getSceneThumbnail(year)} 
                  alt={`${year}`} 
                  className="w-full h-full object-cover"
                  onError={(e) => {
                    (e.target as HTMLImageElement).src = `/api/imagery/tile?mission=Sentinel-2&year=${year}`;
                  }}
                />
                {isFuture && (
                  <span className="absolute inset-0 bg-purple-900/30 flex items-center justify-center text-[8px] font-mono text-purple-300 font-bold">
                    PROJECTION
                  </span>
                )}
              </div>
              <div className={`text-[10px] font-bold font-mono ${isFuture ? 'text-purple-300' : 'text-white'}`}>
                {year}
              </div>
              <div className="text-[7.5px] text-slate-400 truncate w-full mt-0.5">
                {getMissionLabel(year)}
              </div>
            </div>
          );
        })}
      </div>

      {/* Scrub Bar Slider */}
      <div className="px-2 pt-1">
        <input
          type="range"
          min={1985}
          max={2050}
          step={5}
          value={currentYear}
          onChange={(e) => onYearChange(Number(e.target.value))}
          className="w-full accent-cyan-400 h-1.5 bg-space-950 rounded-lg cursor-pointer"
        />
        <div className="flex justify-between text-[9px] font-mono text-slate-500 mt-1">
          <span>1985 (Landsat 5 TM)</span>
          <span>2005 (Landsat 7 ETM+)</span>
          <span className="text-cyan-accent font-bold">2024 (Sentinel-2 MSI 10m)</span>
          <span className="text-purple-400">2050 (World Model Scenario)</span>
        </div>
      </div>

      {/* 5 Analytical Output Cards */}
      <div className="grid grid-cols-5 gap-2.5 pt-2 border-t border-slate-800/80">
        {/* Card 1: Land Cover */}
        <div className="bg-[#0b1222] border border-[#1e293b] rounded-lg p-2 flex flex-col justify-between">
          <div className="flex items-center justify-between mb-1">
            <span className="text-[10px] font-bold text-white font-mono">Land Cover ({currentYear})</span>
          </div>
          <div className="h-14 rounded overflow-hidden mb-1.5 relative bg-[#030612] border border-slate-800">
            <img
              src={buildTileUrl(currentYear, 'lulc')}
              alt="Land Cover Map"
              className="w-full h-full object-cover"
              onError={(e) => {
                (e.target as HTMLImageElement).src = buildTileUrl(currentYear, 'true_color');
              }}
            />
            <div className="absolute inset-0 bg-gradient-to-t from-black/50 to-transparent" />
          </div>
          <div className="grid grid-cols-2 gap-x-2 gap-y-0.5 text-[8px] font-mono text-slate-300">
            <span className="flex items-center gap-1">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
              Veg: <strong>{vegPct.toFixed(1)}%</strong>
            </span>
            <span className="flex items-center gap-1">
              <span className="w-1.5 h-1.5 rounded-full bg-rose-400" />
              Built: <strong>{builtPct.toFixed(1)}%</strong>
            </span>
            <span className="flex items-center gap-1">
              <span className="w-1.5 h-1.5 rounded-full bg-amber-400" />
              Agri: <strong>{barrenPct.toFixed(1)}%</strong>
            </span>
            <span className="flex items-center gap-1">
              <span className="w-1.5 h-1.5 rounded-full bg-blue-400" />
              Water: <strong>{waterPct.toFixed(1)}%</strong>
            </span>
          </div>
        </div>

        {/* Card 2: NDVI */}
        <div className="bg-[#0b1222] border border-[#1e293b] rounded-lg p-2 flex flex-col justify-between">
          <div className="flex items-center justify-between mb-1">
            <span className="text-[10px] font-bold text-white font-mono">NDVI ({currentYear})</span>
          </div>
          <div className="h-14 rounded overflow-hidden mb-1.5 relative border border-slate-800 bg-[#030612]">
            <img
              src={buildTileUrl(currentYear, 'ndvi')}
              alt="NDVI Map"
              className="w-full h-full object-cover"
              onError={(e) => {
                (e.target as HTMLImageElement).src = buildTileUrl(currentYear, 'true_color');
              }}
            />
          </div>
          <div className="space-y-1">
            <div className="h-1.5 w-full rounded bg-gradient-to-r from-red-500 via-yellow-400 to-emerald-500" />
            <div className="flex justify-between text-[8px] text-slate-400 font-mono">
              <span>-0.2</span>
              <span className="text-emerald-400 font-bold">{ndviMean.toFixed(2)} Mean</span>
              <span>0.8</span>
            </div>
          </div>
        </div>

        {/* Card 3: Change Detection */}
        <div className="bg-[#0b1222] border border-[#1e293b] rounded-lg p-2 flex flex-col justify-between">
          <div className="flex items-center justify-between mb-1">
            <span className="text-[10px] font-bold text-white font-mono">Change ({earliestYear}–{currentYear})</span>
          </div>
          <div className="h-14 rounded overflow-hidden mb-1.5 relative border border-slate-800 bg-slate-950">
            <img
              src={buildTileUrl(currentYear, 'swir')}
              alt="Change Detection Mask"
              className="w-full h-full object-cover"
              onError={(e) => {
                (e.target as HTMLImageElement).src = buildTileUrl(currentYear, 'true_color');
              }}
            />
          </div>
          <div className="flex items-center justify-between text-[8px] text-slate-300 font-mono">
            <span className="flex items-center gap-1"><span className="w-1.5 h-1.5 rounded-full bg-rose-500" />Urban</span>
            <span className="flex items-center gap-1"><span className="w-1.5 h-1.5 rounded-full bg-emerald-500" />Canopy</span>
            <span className="flex items-center gap-1"><span className="w-1.5 h-1.5 rounded-full bg-blue-500" />Water</span>
          </div>
        </div>

        {/* Card 4: Urban Growth */}
        <div className="bg-[#0b1222] border border-[#1e293b] rounded-lg p-2 flex flex-col justify-between">
          <div className="flex items-center justify-between mb-1">
            <span className="text-[10px] font-bold text-white font-mono">Urban Growth ({earliestYear} → {currentYear})</span>
          </div>
          <div className="h-14 rounded overflow-hidden mb-1.5 grid grid-cols-2 gap-1 border border-slate-800 p-0.5 bg-slate-950">
            <div className="h-full rounded overflow-hidden relative">
              <img
                src={getSceneThumbnail(earliestYear)}
                alt={`${earliestYear}`}
                className="w-full h-full object-cover"
              />
              <span className="absolute bottom-0.5 left-0.5 bg-black/80 px-1 text-[7px] text-slate-300 font-mono">{earliestYear}</span>
            </div>
            <div className="h-full rounded overflow-hidden relative">
              <img
                src={getSceneThumbnail(currentYear)}
                alt={`${currentYear}`}
                className="w-full h-full object-cover"
              />
              <span className="absolute bottom-0.5 left-0.5 bg-black/80 px-1 text-[7px] text-cyan-300 font-mono">{currentYear}</span>
            </div>
          </div>
          <div className="text-[8px] text-cyan-400 font-mono text-center">
            {Number(urbanGrowthDelta) >= 0 ? `+${urbanGrowthDelta}%` : `${urbanGrowthDelta}%`} Built-Up Change
          </div>
        </div>

        {/* Card 5: Time-lapse */}
        <div className="bg-[#0b1222] border border-[#1e293b] rounded-lg p-2 flex flex-col justify-between">
          <div className="flex items-center justify-between mb-1">
            <span className="text-[10px] font-bold text-white font-mono">Time-lapse ({earliestYear}–{currentYear})</span>
          </div>
          <div className="h-14 rounded overflow-hidden mb-1.5 relative border border-slate-800 group">
            <img
              src={getSceneThumbnail(currentYear)}
              alt="Timelapse Preview"
              className="w-full h-full object-cover"
            />
            <div className="absolute inset-0 bg-black/40 flex items-center justify-center">
              <button
                onClick={() => setIsPlaying(!isPlaying)}
                className="w-7 h-7 rounded-full bg-cyan-500/80 hover:bg-cyan-400 text-white flex items-center justify-center shadow-lg transition-transform group-hover:scale-110"
              >
                {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5 ml-0.5" />}
              </button>
            </div>
            <span className="absolute bottom-0.5 right-1 text-[7px] font-mono text-white bg-black/80 px-1 rounded">
              {currentYear}
            </span>
          </div>
          <div className="flex items-center justify-between text-[8px] text-slate-400 font-mono">
            <span>Multi-Decade Loop</span>
            <span className="text-cyan-400 font-bold">{isPlaying ? 'PLAYING' : 'READY'}</span>
          </div>
        </div>
      </div>
    </div>
  );
};
