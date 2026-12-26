import React, { useState } from 'react';
import { 
  Sliders, Eye, Layers, Activity, Sparkles, 
  Info, BarChart3, RefreshCw, CheckCircle2, ChevronRight
} from 'lucide-react';
import { SatelliteScene, LocationInfo } from '../../types';

interface SpectralAnalysisWorkspaceProps {
  location: LocationInfo;
  scenes: SatelliteScene[];
  selectedScene?: SatelliteScene | null;
  selectedYear: number;
}

interface SpectralPreset {
  id: string;
  name: string;
  bands: { r: string; g: string; b: string };
  bandCodes: { r: string; g: string; b: string };
  description: string;
  application: string;
}

export const SpectralAnalysisWorkspace: React.FC<SpectralAnalysisWorkspaceProps> = ({
  location,
  scenes,
  selectedScene,
  selectedYear
}) => {
  const activeScene = selectedScene || scenes.find(s => s.year === selectedYear) || scenes[0];
  const mission = activeScene?.mission || (selectedYear >= 2015 ? 'Sentinel-2' : 'Landsat');
  const sceneYear = activeScene?.year || selectedYear;
  const sceneSourceUrl = activeScene?.thumbnail_url && activeScene.thumbnail_url.startsWith('http')
    ? activeScene.thumbnail_url
    : '';

  const presets: SpectralPreset[] = [
    {
      id: 'true_color',
      name: 'True Color Natural RGB',
      bands: { r: 'B04 (Red)', g: 'B03 (Green)', b: 'B02 (Blue)' },
      bandCodes: { r: 'B04', g: 'B03', b: 'B02' },
      description: 'Standard human-vision spectrum composition showing natural surface appearance.',
      application: 'General baseline topography, urban footprint, water body outlines.',
    },
    {
      id: 'false_color',
      name: 'False Color Infrared (NIR)',
      bands: { r: 'B08 (NIR)', g: 'B04 (Red)', b: 'B03 (Green)' },
      bandCodes: { r: 'B08', g: 'B04', b: 'B03' },
      description: 'Vigorous vegetation absorbs red light and reflects strongly in the near-infrared, appearing bright crimson red.',
      application: 'Tree canopy density, crop vigor, chlorophyll dynamics, wetland boundaries.',
    },
    {
      id: 'swir',
      name: 'Shortwave Infrared (SWIR Composite)',
      bands: { r: 'B12 (SWIR2)', g: 'B08 (NIR)', b: 'B04 (Red)' },
      bandCodes: { r: 'B12', g: 'B08', b: 'B04' },
      description: 'Penetrates atmospheric haze and smoke. Delineates moisture stress, soil moisture, and active burn scars.',
      application: 'Soil moisture content, fire scars, mineral mapping, geological structures.',
    },
    {
      id: 'ndvi',
      name: 'NDVI (Normalized Difference Vegetation Index)',
      bands: { r: '(NIR - Red)', g: '/', b: '(NIR + Red)' },
      bandCodes: { r: 'B08', g: 'B04', b: 'B04' },
      description: 'Calibrated chlorophyll absorption index spanning -1.0 to +1.0. High values (+0.6 to +0.8) indicate dense healthy tree canopies.',
      application: 'Deforestation tracking, urban canopy degradation, agricultural yields.',
    },
    {
      id: 'ndwi',
      name: 'NDWI (Normalized Difference Water Index)',
      bands: { r: '(Green - NIR)', g: '/', b: '(Green + NIR)' },
      bandCodes: { r: 'B03', g: 'B08', b: 'B08' },
      description: 'Maximizes reflectance of water bodies while attenuating soil and terrestrial vegetation reflectance.',
      application: 'Lake surface area contraction, flood mapping, reservoir storage telemetry.',
    }
  ];

  const [activePreset, setActivePreset] = useState<SpectralPreset>(presets[0]);
  const [isCustomComposite, setIsCustomComposite] = useState(false);
  const [bandR, setBandR] = useState('B04');
  const [bandG, setBandG] = useState('B03');
  const [bandB, setBandB] = useState('B02');

  const handleSelectPreset = (preset: SpectralPreset) => {
    setActivePreset(preset);
    setIsCustomComposite(false);
    setBandR(preset.bandCodes.r);
    setBandG(preset.bandCodes.g);
    setBandB(preset.bandCodes.b);
  };

  const handleBandChange = (channel: 'r' | 'g' | 'b', value: string) => {
    setIsCustomComposite(true);
    if (channel === 'r') setBandR(value);
    if (channel === 'g') setBandG(value);
    if (channel === 'b') setBandB(value);
  };

  const compositeMode = isCustomComposite ? 'custom' : activePreset.id;
  const previewUrl = `/api/imagery/tile?mission=${encodeURIComponent(mission)}&year=${sceneYear}&loc=${encodeURIComponent(location.id)}&composite=${compositeMode}&r=${bandR}&g=${bandG}&b=${bandB}${activeScene?.id ? `&scene_id=${encodeURIComponent(activeScene.id)}` : ''}${sceneSourceUrl ? `&source_url=${encodeURIComponent(sceneSourceUrl)}` : ''}`;

  const availableBands = [
    { code: 'B01', name: 'Coastal Aerosol (443 nm)' },
    { code: 'B02', name: 'Blue (490 nm)' },
    { code: 'B03', name: 'Green (560 nm)' },
    { code: 'B04', name: 'Red (665 nm)' },
    { code: 'B05', name: 'Vegetation Red Edge (705 nm)' },
    { code: 'B08', name: 'NIR Near-Infrared (842 nm)' },
    { code: 'B11', name: 'SWIR-1 (1610 nm)' },
    { code: 'B12', name: 'SWIR-2 (2190 nm)' },
  ];

  return (
    <div className="flex-1 flex flex-col h-full overflow-y-auto p-6 max-w-7xl mx-auto space-y-6">
      {/* 1. Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-cyan-500/20">
        <div>
          <h2 className="text-xl font-bold text-white flex items-center gap-2 font-mono">
            <Sliders className="w-5 h-5 text-cyan-400" />
            <span>Multi-Spectral Raster & Band Composition Studio</span>
          </h2>
          <p className="text-xs text-slate-400 mt-1">
            Perform band ratioing, index computation, and spectral composite transformations for {location.name}.
          </p>
        </div>

        <div className="flex items-center space-x-3 font-mono text-xs text-slate-300 bg-space-950 px-3 py-1.5 rounded-lg border border-slate-800">
          {activeScene && (
            <>
              <span className="text-slate-400">Active Scene:</span>
              <span className="text-emerald-400 font-bold truncate max-w-[220px]" title={activeScene.id}>
                {activeScene.id}
              </span>
              <span className="text-slate-600">|</span>
            </>
          )}
          <span className="text-slate-400">Sensor:</span>
          <span className="text-cyan-400 font-bold">{activeScene?.sensor || 'MSI L2A / OLI'}</span>
        </div>
      </div>

      {/* 2. Preset Selector Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
        {presets.map((preset) => {
          const isSelected = !isCustomComposite && activePreset.id === preset.id;
          return (
            <button
              key={preset.id}
              onClick={() => handleSelectPreset(preset)}
              className={`p-3 rounded-xl border text-left transition-all flex flex-col justify-between ${
                isSelected
                  ? 'bg-cyan-500/15 border-cyan-400 ring-2 ring-cyan-500/30 shadow-lg shadow-cyan-500/20'
                  : 'bg-[#070e24]/70 border-slate-800/80 hover:border-cyan-500/40 text-slate-400 hover:text-white'
              }`}
            >
              <div>
                <div className={`text-xs font-bold ${isSelected ? 'text-cyan-300' : 'text-white'}`}>
                  {preset.name}
                </div>
                <div className="text-[10px] font-mono text-slate-400 mt-1">
                  R: {preset.bands.r.split(' ')[0]} • G: {preset.bands.g.split(' ')[0]} • B: {preset.bands.b.split(' ')[0]}
                </div>
              </div>
              <div className="mt-3 flex items-center text-[10px] font-mono text-cyan-400 font-semibold">
                <span>Inspect Composite</span>
                <ChevronRight className="w-3 h-3 ml-1" />
              </div>
            </button>
          );
        })}
      </div>

      {/* 3. Main Display: Interactive Composite Preview (Left) + Interactive Band Selector & Spectral Profile (Right) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        
        {/* Left: Large Raster Composite Canvas */}
        <div className="lg:col-span-7 flex flex-col space-y-3">
          <div className="relative h-[420px] rounded-2xl overflow-hidden bg-[#030612] border border-cyan-500/30 shadow-2xl flex items-center justify-center">
            <img
              src={previewUrl}
              alt={isCustomComposite ? `Custom Composite (${bandR}/${bandG}/${bandB})` : activePreset.name}
              className="w-full h-full object-cover"
              onError={(e) => {
                (e.target as HTMLImageElement).src = `/api/imagery/tile?mission=Sentinel-2&year=2024&composite=${compositeMode}&r=${bandR}&g=${bandG}&b=${bandB}`;
              }}
            />

            {/* Overlaid Composite Name Badge */}
            <div className="absolute top-4 left-4 px-3 py-1.5 rounded-lg bg-[#040816]/90 border border-cyan-500/30 backdrop-blur-md">
              <div className="text-xs font-bold text-white font-mono">
                {isCustomComposite ? `Custom Band Composite (${bandR} / ${bandG} / ${bandB})` : activePreset.name}
              </div>
              <div className="text-[10px] text-cyan-400 font-mono">
                Formula: {isCustomComposite ? `R: ${bandR} + G: ${bandG} + B: ${bandB}` : `${activePreset.bands.r} + ${activePreset.bands.g} + ${activePreset.bands.b}`}
              </div>
            </div>

            {/* Spectral Index Colorbar Legend for NDVI / NDWI */}
            {!isCustomComposite && (activePreset.id === 'ndvi' || activePreset.id === 'ndwi') && (
              <div className="absolute bottom-4 left-4 px-3 py-2 rounded-lg bg-[#040816]/90 border border-cyan-500/30 backdrop-blur-md">
                <div className="text-[9px] font-mono text-slate-300 mb-1 uppercase">
                  {activePreset.id === 'ndvi' ? 'NDVI Index (-0.2 to +0.8)' : 'NDWI Index (-0.4 to +0.4)'}
                </div>
                <div
                  className="w-40 h-2 rounded-full border border-slate-700"
                  style={{
                    background: activePreset.id === 'ndvi'
                      ? 'linear-gradient(to right, #bf2e26, #f5e640, #1fa036)'
                      : 'linear-gradient(to right, #6b4c33, #33857a, #05d5fc)'
                  }}
                />
                <div className="flex justify-between text-[8px] font-mono text-slate-400 mt-0.5">
                  <span>{activePreset.id === 'ndvi' ? 'Barren/Urban' : 'Dry Land'}</span>
                  <span>{activePreset.id === 'ndvi' ? 'Dense Canopy' : 'Open Water'}</span>
                </div>
              </div>
            )}

            {/* Scale Bar */}
            <div className="absolute bottom-4 right-4 px-3 py-1 rounded bg-[#040816]/90 border border-slate-700 text-[10px] font-mono text-slate-300">
              BOA Level-2A Surface Reflectance
            </div>
          </div>

          <div className="p-3.5 rounded-xl bg-[#070e24]/70 border border-cyan-500/20 text-xs text-slate-300">
            <strong className="text-cyan-300 font-mono uppercase">Spectral Explanation: </strong>
            {activePreset.description}
          </div>
        </div>

        {/* Right: Interactive Band Selector & Physical Response */}
        <div className="lg:col-span-5 flex flex-col space-y-4">
          {/* Custom Band Mapping Form */}
          <div className="p-4 rounded-xl bg-[#070e24]/90 border border-cyan-500/25 space-y-3">
            <div className="text-xs font-mono font-bold uppercase tracking-wider text-cyan-400 flex items-center gap-1.5">
              <Layers className="w-4 h-4" />
              <span>Custom Band Composition</span>
            </div>

            <div className="space-y-2.5 text-xs font-mono">
              <div>
                <label className="text-red-400 font-bold block mb-1">Red Channel Assignment:</label>
                <select
                  value={bandR}
                  onChange={(e) => handleBandChange('r', e.target.value)}
                  className="w-full bg-[#030612] border border-slate-800 rounded-lg p-2 text-white focus:outline-none focus:border-red-400"
                >
                  {availableBands.map(b => (
                    <option key={b.code} value={b.code}>{b.code} - {b.name}</option>
                  ))}
                </select>
              </div>

              <div>
                <label className="text-emerald-400 font-bold block mb-1">Green Channel Assignment:</label>
                <select
                  value={bandG}
                  onChange={(e) => handleBandChange('g', e.target.value)}
                  className="w-full bg-[#030612] border border-slate-800 rounded-lg p-2 text-white focus:outline-none focus:border-emerald-400"
                >
                  {availableBands.map(b => (
                    <option key={b.code} value={b.code}>{b.code} - {b.name}</option>
                  ))}
                </select>
              </div>

              <div>
                <label className="text-blue-400 font-bold block mb-1">Blue Channel Assignment:</label>
                <select
                  value={bandB}
                  onChange={(e) => handleBandChange('b', e.target.value)}
                  className="w-full bg-[#030612] border border-slate-800 rounded-lg p-2 text-white focus:outline-none focus:border-blue-400"
                >
                  {availableBands.map(b => (
                    <option key={b.code} value={b.code}>{b.code} - {b.name}</option>
                  ))}
                </select>
              </div>
            </div>
          </div>

          {/* Practical Remote Sensing Application */}
          <div className="p-4 rounded-xl bg-[#070e24]/90 border border-cyan-500/25 space-y-2 flex-1">
            <div className="text-xs font-mono font-bold uppercase tracking-wider text-slate-300 flex items-center gap-1.5">
              <Activity className="w-4 h-4 text-cyan-400" />
              <span>Target Remote Sensing Application</span>
            </div>
            <p className="text-xs text-slate-300 leading-relaxed">
              {activePreset.application}
            </p>

            <div className="pt-3 border-t border-slate-800 text-[11px] font-mono text-slate-400 space-y-1">
              <div>Wavelength Span: 400 nm - 2200 nm</div>
              <div>Atmospheric Correction: Sen2Cor 2.10 BOA</div>
              <div className="text-emerald-400">Atmospheric Absorption Window: Clear</div>
            </div>
          </div>
        </div>

      </div>
    </div>
  );
};
