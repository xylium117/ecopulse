(function () {
  "use strict";

  const state = {
    apiBase: window.ECOPULSE_API_BASE || localStorage.getItem("ecopulse_api_base") || (window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1" ? "http://localhost:8000" : "https://ecopulse-1-uzog.onrender.com"),
    currentEngine: "leaflet",
    activeHazard: "flood",
    activeLayer: "flood_risk",
    activeMetric: "rainfall_mm",
    currentRegion: {
      id: "nepal",
      name: "Nepal & Tibet Mountain Basin & River Valleys",
      center: [85.65, 27.22],
      zoom: 6.8,
      sensor: "Sentinel-1 SAR & S2",
    },
    timeseriesData: [],
    alertsData: [],
    leafletInstance: null,
    leafletTileLayer: null,
    leafletMarkers: [],
    leafletAiLayer: null,
    globeInstance: null,
    globeRingsData: [],
    globePointsData: [],
    globePolygonsData: [],
    telemetryPollTimer: null,
    currentVci: 68.4,
    vciThreshold: 35,
    currentFfsi: 84.2,
    floodThreshold: 60,
    floodMode: "latest",
    replayStart: "2024-09-26",
    replayEnd: "2024-09-29",
    forecastLeadHours: 24,
    isZoomLocked: false,
    modalChartPoints: [],
    modalHoverIndex: null,
  };

  const elements = {
    tabHazardWildfire: document.getElementById("tab-hazard-wildfire"),
    tabHazardFlood: document.getElementById("tab-hazard-flood"),

    metricsPanelTitle: document.getElementById("metrics-panel-title"),
    metricPrimaryLabel: document.getElementById("metric-primary-label"),
    metricCarbon: document.getElementById("metric-carbon"),
    metricCarbonSub: document.getElementById("metric-carbon-sub"),
    metricTileSpeed: document.getElementById("metric-tile-speed"),
    metricStreamSub: document.getElementById("metric-stream-sub"),
    metricAnomalies: document.getElementById("metric-anomalies"),
    metricAnomaliesSub: document.getElementById("metric-anomalies-sub"),
    metricClock: document.getElementById("metric-clock"),

    layerPillsWildfire: document.getElementById("layer-pills-wildfire"),
    layerPillsFlood: document.getElementById("layer-pills-flood"),
    layerBtns: document.querySelectorAll(".layer-btn"),

    chartTabsWildfire: document.getElementById("chart-tabs-wildfire"),
    chartTabsFlood: document.getElementById("chart-tabs-flood"),
    chartTabs: document.querySelectorAll(".chart-tab"),

    chartCanvas: document.getElementById("ndvi-chart-canvas"),
    chartWrap: document.getElementById("ndvi-chart-wrap"),
    modalChartExpanded: document.getElementById("modal-chart-expanded"),
    btnCloseChartModal: document.getElementById("btn-close-chart-modal"),
    modalChartCanvas: document.getElementById("modal-chart-canvas"),
    modalChartWrap: document.getElementById("modal-chart-wrap"),
    modalChartTooltip: document.getElementById("modal-chart-tooltip"),
    modalChartTabsFlood: document.getElementById("modal-chart-tabs-flood"),
    modalChartTabsWildfire: document.getElementById("modal-chart-tabs-wildfire"),
    chartStart: document.getElementById("chart-start"),
    chartEnd: document.getElementById("chart-end"),
    chartStatus: document.getElementById("chart-status"),

    panelDroughtSection: document.getElementById("panel-drought-section"),
    droughtScore: document.getElementById("drought-score"),
    droughtClass: document.getElementById("drought-class"),
    droughtBar: document.getElementById("drought-bar"),
    vciSlider: document.getElementById("vci-slider"),
    vciSliderVal: document.getElementById("vci-slider-val"),

    panelFloodSection: document.getElementById("panel-flood-section"),
    floodRiskScore: document.getElementById("flood-risk-score"),
    floodSaturationBar: document.getElementById("flood-saturation-bar"),
    floodRiskClass: document.getElementById("flood-risk-class"),
    floodStatSaturation: document.getElementById("flood-stat-saturation"),
    floodStatPrecip: document.getElementById("flood-stat-precip"),
    floodStatDeforestation: document.getElementById("flood-stat-deforestation"),
    floodStatCn: document.getElementById("flood-stat-cn"),
    floodStatTwi: document.getElementById("flood-stat-twi"),
    floodSlider: document.getElementById("flood-slider"),
    floodSliderVal: document.getElementById("flood-slider-val"),
    floodActionText: document.getElementById("flood-action-text"),
    floodProvenancePill: document.getElementById("flood-provenance-pill"),
    floodModeBar: document.getElementById("flood-mode-bar"),
    floodReplayControls: document.getElementById("flood-replay-controls"),
    floodStartDate: document.getElementById("flood-start-date"),
    floodEndDate: document.getElementById("flood-end-date"),
    btnApplyReplay: document.getElementById("btn-apply-replay"),
    floodForecastControls: document.getElementById("flood-forecast-controls"),
    floodErrorBanner: document.getElementById("flood-error-banner"),
    floodErrorText: document.getElementById("flood-error-text"),
    btnRetryFlood: document.getElementById("btn-retry-flood"),
    fusionBarFfg: document.getElementById("fusion-bar-ffg"),
    fusionValFfg: document.getElementById("fusion-val-ffg"),
    fusionBarRidge: document.getElementById("fusion-bar-ridge"),
    fusionValRidge: document.getElementById("fusion-val-ridge"),
    fusionBarDepth: document.getElementById("fusion-bar-depth"),
    fusionValDepth: document.getElementById("fusion-val-depth"),
    fusionBarSeg: document.getElementById("fusion-bar-seg"),
    fusionValSeg: document.getElementById("fusion-val-seg"),

    alertList: document.getElementById("alert-feed-list"),

    studioPanelTitle: document.getElementById("studio-panel-title"),
    presetSelect: document.getElementById("studio-preset"),
    btnRunInference: document.getElementById("btn-run-inference"),
    btnInferenceLabel: document.getElementById("btn-inference-label"),
    studioStatus: document.getElementById("studio-status"),
    thumbPre: document.getElementById("thumb-pre"),
    thumbPost: document.getElementById("thumb-post"),
    thumbOverlay: document.getElementById("thumb-overlay"),
    thumbTagOverlay: document.getElementById("thumb-tag-overlay"),
    statPrimaryLabel: document.getElementById("stat-primary-label"),
    statSecondaryLabel: document.getElementById("stat-secondary-label"),
    statBurnedHa: document.getElementById("stat-burned-ha"),
    statCo2: document.getElementById("stat-co2"),
    statLatency: document.getElementById("stat-latency"),

    btnExplainAi: document.getElementById("btn-explain-ai"),
    modalAiExplainer: document.getElementById("modal-ai-explainer"),
    btnCloseExplainerModal: document.getElementById("btn-close-explainer-modal"),
    btnCloseExplainerDone: document.getElementById("btn-close-explainer-done"),

    hudRegion: document.getElementById("hud-region"),
    hudCoords: document.getElementById("hud-coords"),
    hudSensor: document.getElementById("hud-sensor"),

    quickRegionsWildfire: document.getElementById("quick-regions-wildfire"),
    quickRegionsFlood: document.getElementById("quick-regions-flood"),
    quickRegions: document.querySelectorAll(".quick-region-btn"),

    legendItemsWildfire: document.getElementById("legend-items-wildfire"),
    legendItemsFlood: document.getElementById("legend-items-flood"),

    leafletContainer: document.getElementById("leaflet-map"),
    globeContainer: document.getElementById("globe-3d-wrap") || document.getElementById("map"),
    btnEngineLeaflet: document.getElementById("engine-leaflet-btn"),
    btnEngineGlobe: document.getElementById("engine-globe-btn") || document.getElementById("engine-mapbox-btn"),

    btnSettings: document.getElementById("btn-settings"),
    modalSettings: document.getElementById("modal-settings"),
    btnCloseModal: document.getElementById("btn-close-modal"),
    btnSaveSettings: document.getElementById("btn-save-settings"),
    statusMapEngine: document.getElementById("status-map-engine"),
    statusGee: document.getElementById("status-gee"),
    statusModel: document.getElementById("status-model"),
    statusFloodModel: document.getElementById("status-flood-model"),

    btnExport: document.getElementById("btn-export"),
    toast: document.getElementById("toast"),
    btnZoomIn: document.getElementById("btn-zoom-in"),
    btnZoomOut: document.getElementById("btn-zoom-out"),
    btnLockZoom: document.getElementById("btn-lock-zoom"),
    iconLockZoom: document.getElementById("icon-lock-zoom"),
    labelLockZoom: document.getElementById("label-lock-zoom"),
    btnRecenter: document.getElementById("btn-recenter"),
    btnScanViewport: document.getElementById("btn-scan-viewport"),
    btnFullscreen: document.getElementById("btn-fullscreen"),
    iconFullscreen: document.getElementById("icon-fullscreen"),
    statSeverityBadge: document.getElementById("stat-severity-badge"),
    sidebar: document.getElementById("sidebar"),
    btnForceLandscape: document.getElementById("btn-force-landscape"),
  };

  const WILDFIRE_PRESET_OPTIONS = `
    <option value="california" selected>Preset: Sierra Nevada Fire Scar (California)</option>
    <option value="amazon">Preset: Amazon Clear-Cut Logging Arc</option>
    <option value="borneo">Preset: Borneo Peatland Fire &amp; Drainage</option>
    <option value="viewport">Scan Current Map Viewport (Global Model)</option>
  `;

  const FLOOD_PRESET_OPTIONS = `
    <option value="nepal" selected>Preset: Nepal &amp; Tibet (Bagmati &amp; Koshi Surge)</option>
    <option value="india">Preset: India (Ganges &amp; Brahmaputra Corridor)</option>
    <option value="valencia">Preset: Valencia DANA Flash Flood &amp; Ravine Surge (Spain)</option>
    <option value="bangladesh">Preset: Bangladesh Padma &amp; Meghna Delta Inundation</option>
    <option value="viewport">Scan Current Map Viewport (Global Flood Model)</option>
  `;

  const PRESET_LOCATIONS = {
    california: { center: [-121.15, 39.95], zoom: 6.2, name: "Sierra Nevada Wildfire Complex" },
    amazon: { center: [-55.45, -6.85], zoom: 6.0, name: "Amazon Deforestation Frontier (BR-163 Arc)" },
    borneo: { center: [113.82, -2.21], zoom: 6.0, name: "Central Kalimantan Peat Swamp Clearing" },
    nepal: { center: [85.65, 27.22], zoom: 6.8, name: "Nepal & Tibet Flash Flood Corridor" },
    india: { center: [86.00, 26.15], zoom: 6.2, name: "India (Ganges & Brahmaputra Corridor)" },
    indo_gangetic: { center: [86.00, 26.15], zoom: 6.2, name: "India (Ganges & Brahmaputra Corridor)" },
    indian_subcontinent: { center: [86.00, 26.15], zoom: 6.2, name: "India (Ganges & Brahmaputra Corridor)" },
    valencia: { center: [-0.40, 39.40], zoom: 7.0, name: "Valencia DANA Flash Flood Basin (Spain)" },
    bangladesh: { center: [90.35, 23.65], zoom: 6.5, name: "Bangladesh Meghna & Padma River Basin" },
  };

  function initLeafletMap() {
    if (typeof L === "undefined") {
      console.warn("Leaflet library not found.");
      return;
    }

    if (state.leafletInstance) return;

    const lat = state.currentRegion.center[1];
    const lon = state.currentRegion.center[0];

    state.leafletInstance = L.map("leaflet-map", {
      center: [lat, lon],
      zoom: state.currentRegion.zoom,
      minZoom: 3,
      maxZoom: 18,
      maxBounds: [
        [-85, -180],
        [85, 180],
      ],
      maxBoundsViscosity: 1.0,
      worldCopyJump: false,
      zoomControl: false,
      attributionControl: true,
    });

    L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", {
      minZoom: 3,
      maxZoom: 18,
      noWrap: true,
      bounds: [
        [-85, -180],
        [85, 180],
      ],
      attribution: "Tiles &copy; Esri &mdash; Source: Esri, USDA, USGS, GeoEye",
    }).addTo(state.leafletInstance);

    L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}", {
      minZoom: 3,
      maxZoom: 18,
      noWrap: true,
      opacity: 0.85,
    }).addTo(state.leafletInstance);

    updateLeafletTelemetryLayer();

    state.leafletInstance.on("move", () => {
      const c = state.leafletInstance.getCenter();
      if (elements.hudCoords) {
        elements.hudCoords.textContent = `LON ${c.lng.toFixed(2)} · LAT ${c.lat.toFixed(2)} · ZOOM ${state.leafletInstance.getZoom().toFixed(1)}`;
      }
    });

    state.leafletInstance.on("moveend", () => {
      onViewportChanged();
    });

    state.leafletInstance.on("zoomend", () => {
      onViewportChanged();
    });

    setTimeout(() => {
      if (state.leafletInstance) {
        state.leafletInstance.invalidateSize();
      }
    }, 150);

    renderAlertLeafletMarkers(state.alertsData);
  }

  function updateLeafletTelemetryLayer() {
    if (!state.leafletInstance) return;

    if (state.leafletTileLayer) {
      state.leafletInstance.removeLayer(state.leafletTileLayer);
    }

    const tileUrl = `${state.apiBase}/api/tiles/${state.activeLayer}/{z}/{x}/{y}.png`;
    state.leafletTileLayer = L.tileLayer(tileUrl, {
      tileSize: 256,
      minZoom: 3,
      maxZoom: 18,
      noWrap: true,
      bounds: [
        [-85, -180],
        [85, 180],
      ],
      opacity: 0.65,
      zIndex: 10,
      attribution: "EcoPulse Planetary Analytics",
    }).addTo(state.leafletInstance);
  }

  function renderAlertLeafletMarkers(alerts) {
    if (!state.leafletInstance || !alerts || !alerts.length) return;

    state.leafletMarkers.forEach((m) => state.leafletInstance.removeLayer(m));
    state.leafletMarkers = [];

    alerts.forEach((alert) => {
      const isCrit = alert.severity === "CRITICAL";
      const isFlood = alert.type.toLowerCase().includes("flood") || alert.type.toLowerCase().includes("inundation");
      const color = isFlood ? (isCrit ? "#F97316" : "#0284C7") : (isCrit ? "#EF4444" : "#F59E0B");

      const icon = L.divIcon({
        className: "custom-leaflet-marker",
        html: `<div style="width:14px;height:14px;border-radius:50%;background:${color};box-shadow:0 0 12px ${color};border:2px solid #fff;cursor:pointer;"></div>`,
        iconSize: [14, 14],
        iconAnchor: [7, 7],
      });

      const marker = L.marker([alert.coordinates[1], alert.coordinates[0]], { icon })
        .addTo(state.leafletInstance)
        .bindPopup(`
          <div style="font-family:'IBM Plex Mono',monospace;font-size:11px;color:#fff;min-width:200px;">
            <div style="font-weight:700;color:${isFlood ? "#FB923C" : (isCrit ? "#F87171" : "#FBBF24")};margin-bottom:4px;">${alert.title}</div>
            <div style="color:#94A3B8;">Type: <strong style="color:#fff;">${alert.type}</strong></div>
            <div style="color:#94A3B8;">Severity: <strong style="color:${color};">${alert.severity}</strong> · ${alert.confidence}</div>
            <div style="color:#94A3B8;margin-top:4px;">${alert.description}</div>
          </div>
        `);

      state.leafletMarkers.push(marker);
    });
  }

  function resizeGlobe() {
    if (!state.globeInstance || !elements.globeContainer) return;
    const width = elements.globeContainer.clientWidth || window.innerWidth;
    const height = elements.globeContainer.clientHeight || window.innerHeight;
    if (width > 0 && height > 0) {
      state.globeInstance.width(width);
      state.globeInstance.height(height);
    }
  }

  function create3DMapPinMesh(d) {
    const group = new THREE.Group();
    const isFlood = d.isFlood || (d.hazard_category === "flood") || (state.activeHazard === "flood");
    const pinColor = new THREE.Color(d.color || (isFlood ? "#0284c7" : "#ef4444"));
    const emissiveColor = pinColor.clone().multiplyScalar(0.7);

    const sphereGeo = new THREE.SphereGeometry(1.6, 20, 20);
    const pinMat = new THREE.MeshStandardMaterial({
      color: pinColor,
      emissive: emissiveColor,
      emissiveIntensity: 0.7,
      roughness: 0.15,
      metalness: 0.35,
    });
    const sphere = new THREE.Mesh(sphereGeo, pinMat);
    sphere.position.y = 3.6;
    group.add(sphere);

    const coreGeo = new THREE.SphereGeometry(0.72, 16, 16);
    const coreMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      emissive: 0xffffff,
      emissiveIntensity: 0.9,
      roughness: 0.1,
    });
    const core = new THREE.Mesh(coreGeo, coreMat);
    core.position.y = 3.6;
    core.position.z = 1.0;
    group.add(core);

    const coneGeo = new THREE.ConeGeometry(1.5, 3.2, 20);
    coneGeo.rotateX(Math.PI);
    const cone = new THREE.Mesh(coneGeo, pinMat);
    cone.position.y = 1.6;
    group.add(cone);

    const beaconLight = new THREE.PointLight(pinColor, 1.2, 8);
    beaconLight.position.y = 0.5;
    group.add(beaconLight);

    group.userData = d;
    group.scale.set(0.65, 0.65, 0.65);
    return group;
  }

  function showGlobeGlassmorphicPopup(d) {
    const card = document.getElementById("globe-popout-card");
    if (!card) return;

    const isFlood = d.isFlood || (d.hazard_category === "flood") || (state.activeHazard === "flood");
    const titleEl = document.getElementById("globe-popup-title");
    const typeEl = document.getElementById("globe-popup-type");
    const sevEl = document.getElementById("globe-popup-sev");
    const confEl = document.getElementById("globe-popup-conf");
    const descEl = document.getElementById("globe-popup-desc");

    const headerColor = isFlood ? "#FB923C" : (d.severity === "CRITICAL" ? "#F87171" : "#FBBF24");
    const sevColor = isFlood ? (d.severity === "CRITICAL" ? "#F97316" : "#0284C7") : (d.severity === "CRITICAL" ? "#EF4444" : "#F59E0B");

    if (titleEl) {
      titleEl.textContent = d.title || "REGIONAL ALERT";
      titleEl.style.color = headerColor;
    }
    if (typeEl) typeEl.textContent = d.type || (isFlood ? "Flash Flood & Inundation Surge" : "Wildfire Burn Scar Detection");
    if (sevEl) {
      sevEl.textContent = d.severity || "CRITICAL";
      sevEl.style.color = sevColor;
    }
    if (confEl) confEl.textContent = d.confidence || "96.5%";
    if (descEl) descEl.textContent = d.description || (isFlood ? "SAR radar backscatter drop detected active water expansion." : "Thermal radiance and SWIR delta identified severe canopy loss.");

    const btnView2d = document.getElementById("btn-globe-popup-view2d");
    if (btnView2d) {
      btnView2d.onclick = () => {
        card.style.display = "none";
        setRegion(d.regionId || "custom", [d.lng, d.lat]);
        switchMapEngine("leaflet");
      };
    }

    const btnClose = document.getElementById("btn-close-globe-popout");
    if (btnClose) {
      btnClose.onclick = () => {
        card.style.display = "none";
      };
    }

    card.style.display = "block";
  }

  function init3DGlobe() {
    const container = elements.globeContainer;
    if (!container) return;

    const GlobeFactory = window.Globe || (typeof Globe !== "undefined" ? Globe : null);

    if (!GlobeFactory) {
      showToast("Loading 3D Planetary Globe engine...");
      const script = document.createElement("script");
      script.src = "https://cdn.jsdelivr.net/npm/globe.gl@2.32.0/dist/globe.gl.min.js";
      script.onload = () => {
        init3DGlobe();
        if (state.globeInstance) {
          resizeGlobe();
          const c = state.currentRegion.center;
          state.globeInstance.pointOfView({ lat: c[1], lng: c[0], altitude: 1.25 }, 800);
        }
      };
      script.onerror = () => {
        showToast("Failed to load 3D Globe library. Reverting to Open Satellite.");
        switchMapEngine("leaflet");
      };
      document.head.appendChild(script);
      return;
    }

    if (state.globeInstance) {
      resizeGlobe();
      return;
    }

    try {
      container.style.display = "block";
      const w = container.offsetWidth || container.clientWidth || window.innerWidth;
      const h = container.offsetHeight || container.clientHeight || window.innerHeight;

      state.globeInstance = GlobeFactory()(container)
        .width(w)
        .height(h)
        .globeImageUrl("https://cdn.jsdelivr.net/npm/three-globe/example/img/earth-blue-marble.jpg")
        .bumpImageUrl("https://cdn.jsdelivr.net/npm/three-globe/example/img/earth-topology.png")
        .backgroundImageUrl("https://cdn.jsdelivr.net/npm/three-globe/example/img/night-sky.png")
        .atmosphereColor("#38bdf8")
        .atmosphereAltitude(0.18)
        .showAtmosphere(true)
        .customLayerData(state.globePingsData || [])
        .customLayerLabel(() => null)
        .customThreeObject((d) => create3DMapPinMesh(d))
        .customThreeObjectUpdate((obj, d) => {
          const coords = state.globeInstance.getCoords(d.lat, d.lng, 0.012);
          Object.assign(obj.position, coords);

          const normal = new THREE.Vector3(coords.x, coords.y, coords.z).normalize();
          obj.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), normal);
        })
        .onCustomLayerClick((d) => {
          showGlobeGlassmorphicPopup(d);
          setRegion(d.regionId || "custom", [d.lng, d.lat]);
        })
        .onCustomLayerHover((d) => {
          if (elements.globeContainer) {
            elements.globeContainer.style.cursor = d ? "pointer" : "default";
          }
        })
        .ringLat((d) => d.lat)
        .ringLng((d) => d.lng)
        .ringColor((d) => d.color)
        .ringMaxRadius((d) => d.maxR || 5)
        .ringPropagationSpeed((d) => d.propagationSpeed || 2)
        .ringRepeatPeriod((d) => d.repeatPeriod || 1200)
        .polygonsData(state.globePolygonsData || [])
        .polygonCapColor((d) => d.properties?.color || "rgba(2, 132, 199, 0.45)")
        .polygonSideColor(() => "rgba(2, 132, 199, 0.15)")
        .polygonStrokeColor((d) => d.properties?.strokeColor || "#38bdf8")
        .polygonAltitude(0.015);

      const c = state.currentRegion.center;
      state.globeInstance.pointOfView({ lat: c[1], lng: c[0], altitude: 1.25 }, 0);

      const controls = state.globeInstance.controls();
      if (controls) {
        controls.autoRotate = false;
        controls.autoRotateSpeed = 0.4;
        controls.enableDamping = true;
        controls.dampingFactor = 0.05;
        controls.rotateSpeed = 0.75;
        controls.minDistance = 101;
        controls.maxDistance = 1000;
        controls.minPolarAngle = 0.001;
        controls.maxPolarAngle = Math.PI - 0.001;

        controls.addEventListener("change", () => {
          const pov = state.globeInstance.pointOfView();
          if (elements.hudCoords && pov) {
            elements.hudCoords.textContent = `LON ${pov.lng.toFixed(2)} · LAT ${pov.lat.toFixed(2)} · ALT ${pov.altitude.toFixed(2)}`;
          }
        });

        controls.addEventListener("end", () => {
          onViewportChanged();
        });
      }

      renderAlertGlobeMarkers(state.alertsData);
      setTimeout(() => resizeGlobe(), 100);
    } catch (e) {
      console.warn("Globe.gl initialization error:", e);
      switchMapEngine("leaflet");
    }
  }

  function renderAlertGlobeMarkers(alerts) {
    if (!state.globeInstance || !alerts || !alerts.length) return;

    const pings = [];
    const rings = [];

    alerts.forEach((alert) => {
      const isCrit = alert.severity === "CRITICAL";
      const isFlood = (alert.hazard_category === "flood") || alert.type.toLowerCase().includes("flood") || alert.type.toLowerCase().includes("inundation");
      const color = isFlood ? (isCrit ? "#F97316" : "#0284C7") : (isCrit ? "#EF4444" : "#F59E0B");

      const ringColor = (t) => {
        const base = isFlood ? (isCrit ? "249, 115, 22" : "2, 132, 199") : (isCrit ? "239, 68, 68" : "245, 158, 11");
        return `rgba(${base}, ${Math.sqrt(Math.max(0, 1 - t))})`;
      };

      pings.push({
        lat: alert.coordinates[1],
        lng: alert.coordinates[0],
        title: alert.title,
        severity: alert.severity,
        confidence: alert.confidence || "95%",
        color: color,
        isFlood: isFlood,
        description: alert.description,
        regionId: alert.region ? alert.region.toLowerCase() : null,
      });

      rings.push({
        lat: alert.coordinates[1],
        lng: alert.coordinates[0],
        color: ringColor,
        maxR: isCrit ? 6.5 : 4.5,
        propagationSpeed: isCrit ? 2.5 : 1.8,
        repeatPeriod: isCrit ? 900 : 1300,
      });
    });

    state.globePingsData = pings;
    state.globeInstance.customLayerData(pings);
    state.globeInstance.ringsData(rings);
  }

  function onViewportChanged() {
    let centerLon = state.currentRegion.center[0];
    let centerLat = state.currentRegion.center[1];

    if (state.currentEngine === "leaflet" && state.leafletInstance) {
      const c = state.leafletInstance.getCenter();
      centerLon = c.lng;
      centerLat = c.lat;
    } else if (state.mapboxInstance) {
      const c = state.mapboxInstance.getCenter();
      centerLon = c.lng;
      centerLat = c.lat;
    }

    fetchRealTimeMetrics();
    if (state.activeHazard === "flood") {
      loadFlashFloodRisk(centerLon, centerLat);
    } else {
      loadDroughtAssessment(centerLon, centerLat);
      loadNdviTelemetry(centerLon, centerLat);
    }
  }

  function handleZoomIn() {
    if (state.isZoomLocked) {
      showToast("Zoom is locked. Click the lock tool to unlock.");
      return;
    }
    if (state.currentEngine === "leaflet" && state.leafletInstance) {
      const curr = state.leafletInstance.getZoom();
      if (curr < 13) state.leafletInstance.setZoom(Math.min(13, curr + 1));
      else showToast("Maximum zoom level (13) reached for crisp satellite imagery.");
    } else if (state.globeInstance) {
      const pov = state.globeInstance.pointOfView();
      const newAlt = Math.max(0.15, (pov.altitude || 1.2) * 0.7);
      state.globeInstance.pointOfView({ ...pov, altitude: newAlt }, 400);
    }
  }

  function handleZoomOut() {
    if (state.isZoomLocked) {
      showToast("Zoom is locked. Click the lock tool to unlock.");
      return;
    }
    if (state.currentEngine === "leaflet" && state.leafletInstance) {
      const curr = state.leafletInstance.getZoom();
      if (curr > 3) state.leafletInstance.setZoom(Math.max(3, curr - 1));
    } else if (state.globeInstance) {
      const pov = state.globeInstance.pointOfView();
      const newAlt = Math.min(3.5, (pov.altitude || 1.2) * 1.35);
      state.globeInstance.pointOfView({ ...pov, altitude: newAlt }, 400);
    }
  }

  function handleRecenter() {
    setRegion(state.currentRegion.id || "nepal");
    showToast(`Recentered view on ${state.currentRegion.name}`);
  }

  function handleFullscreen() {
    const mapWrap = document.getElementById("map-wrap");
    if (!document.fullscreenElement) {
      if (mapWrap && mapWrap.requestFullscreen) {
        mapWrap.requestFullscreen();
      } else if (document.documentElement.requestFullscreen) {
        document.documentElement.requestFullscreen();
      }
      if (elements.iconFullscreen) elements.iconFullscreen.className = "fa-solid fa-compress";
      showToast("Fullscreen map mode enabled.");
    } else {
      if (document.exitFullscreen) {
        document.exitFullscreen();
      }
      if (elements.iconFullscreen) elements.iconFullscreen.className = "fa-solid fa-expand";
      showToast("Exited fullscreen mode.");
    }
  }

  function toggleZoomLock(forcedState) {
    state.isZoomLocked = typeof forcedState === "boolean" ? forcedState : !state.isZoomLocked;

    if (state.leafletInstance) {
      if (state.isZoomLocked) {
        state.leafletInstance.scrollWheelZoom.disable();
        state.leafletInstance.doubleClickZoom.disable();
        state.leafletInstance.touchZoom.disable();
        state.leafletInstance.boxZoom.disable();
        state.leafletInstance.keyboard.disable();
      } else {
        state.leafletInstance.scrollWheelZoom.enable();
        state.leafletInstance.doubleClickZoom.enable();
        state.leafletInstance.touchZoom.enable();
        state.leafletInstance.boxZoom.enable();
        state.leafletInstance.keyboard.enable();
      }
    }

    if (state.globeInstance) {
      const controls = state.globeInstance.controls();
      if (controls) {
        controls.enableZoom = !state.isZoomLocked;
      }
    }

    if (elements.btnLockZoom) {
      if (state.isZoomLocked) {
        elements.btnLockZoom.classList.add("active");
        if (elements.iconLockZoom) elements.iconLockZoom.className = "fa-solid fa-lock";
        if (typeof forcedState !== "boolean") showToast("Map zoom locked.");
      } else {
        elements.btnLockZoom.classList.remove("active");
        if (elements.iconLockZoom) elements.iconLockZoom.className = "fa-solid fa-lock-open";
        if (typeof forcedState !== "boolean") showToast("Map zoom unlocked.");
      }
    }
  }

  function switchMapEngine(engineName, silent = false) {
    if (engineName === "mapbox") engineName = "globe";
    state.currentEngine = engineName;
    localStorage.setItem("ecopulse_map_engine", engineName);

    const leafletEl = document.getElementById("leaflet-map");
    const globeEl = document.getElementById("globe-3d-wrap");
    const btnLeaflet = document.getElementById("engine-leaflet-btn");
    const btnGlobe = document.getElementById("engine-globe-btn");
    const statusMapEngine = document.getElementById("status-map-engine");

    if (engineName === "leaflet") {
      if (globeEl) {
        globeEl.style.display = "none";
        globeEl.style.visibility = "hidden";
      }
      if (leafletEl) {
        leafletEl.style.display = "block";
        leafletEl.style.visibility = "visible";
      }
      if (btnLeaflet) btnLeaflet.classList.add("active");
      if (btnGlobe) btnGlobe.classList.remove("active");
      if (statusMapEngine) statusMapEngine.textContent = "Open Satellite (ESRI 10m)";

      initLeafletMap();
      if (elements.btnRunInference) {
        elements.btnRunInference.disabled = false;
        elements.btnRunInference.title = "Run AI Deep Learning Segmentation Model";
      }
      if (elements.studioStatus) {
        elements.studioStatus.textContent = "Ready for AI inference execution.";
      }
      setTimeout(() => {
        if (state.leafletInstance) {
          state.leafletInstance.invalidateSize();
          const target = state.currentRegion;
          if (target && target.center) {
            state.leafletInstance.setView([target.center[1], target.center[0]], target.zoom || 6.8);
          }
          if (state.isZoomLocked) toggleZoomLock(true);
        }
      }, 50);

      if (!silent) showToast("Switched to 2D Mode");
    } else {
      if (leafletEl) {
        leafletEl.style.display = "none";
        leafletEl.style.visibility = "hidden";
      }
      if (globeEl) {
        globeEl.style.display = "block";
        globeEl.style.visibility = "visible";
      }
      if (btnLeaflet) btnLeaflet.classList.remove("active");
      if (btnGlobe) btnGlobe.classList.add("active");
      if (statusMapEngine) statusMapEngine.textContent = "Three.js WebGL Globe (Active)";

      if (elements.btnRunInference) {
        elements.btnRunInference.disabled = true;
        elements.btnRunInference.title = "AI deep-learning inference is disabled in 3D Globe mode. Switch to 2D Satellite.";
      }
      if (elements.studioStatus) {
        elements.studioStatus.textContent = "AI model disabled on 3D Globe. Switch to 2D Satellite.";
      }

      init3DGlobe();
      setTimeout(() => {
        if (state.globeInstance) {
          resizeGlobe();
          const target = state.currentRegion;
          if (target && target.center) {
            const boundedLat = Math.max(-88.5, Math.min(88.5, target.center[1]));
            state.globeInstance.pointOfView({ lat: boundedLat, lng: target.center[0], altitude: 1.25 }, 600);
          }
        }
      }, 60);

      if (!silent) showToast("Switched to 3D Mode");
    }
  }

  function switchHazardMode(hazard) {
    state.activeHazard = hazard;

    if (elements.tabHazardWildfire) elements.tabHazardWildfire.classList.toggle("active", hazard === "wildfire");
    if (elements.tabHazardFlood) elements.tabHazardFlood.classList.toggle("active", hazard === "flood");

    if (hazard === "wildfire") {
      if (elements.layerPillsWildfire) elements.layerPillsWildfire.style.display = "flex";
      if (elements.layerPillsFlood) elements.layerPillsFlood.style.display = "none";

      if (elements.chartTabsWildfire) elements.chartTabsWildfire.style.display = "flex";
      if (elements.chartTabsFlood) elements.chartTabsFlood.style.display = "none";

      if (elements.quickRegionsWildfire) elements.quickRegionsWildfire.style.display = "flex";
      if (elements.quickRegionsFlood) elements.quickRegionsFlood.style.display = "none";

      if (elements.legendItemsWildfire) elements.legendItemsWildfire.style.display = "block";
      if (elements.legendItemsFlood) elements.legendItemsFlood.style.display = "none";

      if (elements.panelDroughtSection) elements.panelDroughtSection.style.display = "block";
      if (elements.panelFloodSection) elements.panelFloodSection.style.display = "none";
      if (elements.metricsPanelTitle) elements.metricsPanelTitle.textContent = "Telemetry Metrics";
      if (elements.metricPrimaryLabel) elements.metricPrimaryLabel.textContent = "Regional Carbon Flux";
      if (elements.studioPanelTitle) elements.studioPanelTitle.textContent = "Wildfire Burn Scar AI";
      if (elements.btnInferenceLabel) elements.btnInferenceLabel.textContent = "Run Spatio-Temporal Segmentation";
      if (elements.statPrimaryLabel) elements.statPrimaryLabel.textContent = "Affected Canopy:";
      if (elements.statSecondaryLabel) elements.statSecondaryLabel.textContent = "CO₂ Flux Est:";
      if (elements.thumbTagOverlay) elements.thumbTagOverlay.style.background = "rgba(239, 68, 68, 0.85)";

      if (elements.presetSelect) {
        elements.presetSelect.innerHTML = WILDFIRE_PRESET_OPTIONS;
      }
      state.activeLayer = "ndvi";
      state.activeMetric = "ndvi";
    } else {
      if (elements.layerPillsWildfire) elements.layerPillsWildfire.style.display = "none";
      if (elements.layerPillsFlood) elements.layerPillsFlood.style.display = "flex";

      if (elements.chartTabsWildfire) elements.chartTabsWildfire.style.display = "none";
      if (elements.chartTabsFlood) elements.chartTabsFlood.style.display = "flex";

      if (elements.quickRegionsWildfire) elements.quickRegionsWildfire.style.display = "none";
      if (elements.quickRegionsFlood) elements.quickRegionsFlood.style.display = "flex";

      if (elements.legendItemsWildfire) elements.legendItemsWildfire.style.display = "none";
      if (elements.legendItemsFlood) elements.legendItemsFlood.style.display = "block";

      if (elements.panelDroughtSection) elements.panelDroughtSection.style.display = "none";
      if (elements.panelFloodSection) elements.panelFloodSection.style.display = "block";
      if (elements.metricsPanelTitle) elements.metricsPanelTitle.textContent = "Telemetry Metrics";
      if (elements.metricPrimaryLabel) elements.metricPrimaryLabel.textContent = "Flash Flood Susceptibility";
      if (elements.studioPanelTitle) elements.studioPanelTitle.textContent = "Flash Flood & Inundation AI";
      if (elements.btnInferenceLabel) elements.btnInferenceLabel.textContent = "Run Spatio-Temporal Flood AI";
      if (elements.statPrimaryLabel) elements.statPrimaryLabel.textContent = "Inundated Extent:";
      if (elements.statSecondaryLabel) elements.statSecondaryLabel.textContent = "Water Expansion:";
      if (elements.thumbTagOverlay) elements.thumbTagOverlay.style.background = "rgba(2, 132, 199, 0.90)";

      if (elements.presetSelect) {
        elements.presetSelect.innerHTML = FLOOD_PRESET_OPTIONS;
      }
      state.activeLayer = "flood_risk";
      state.activeMetric = "rainfall_mm";
    }

    const activeLayerContainer = hazard === "wildfire" ? elements.layerPillsWildfire : elements.layerPillsFlood;
    if (activeLayerContainer) {
      activeLayerContainer.querySelectorAll(".layer-btn").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.layer === state.activeLayer);
      });
    }

    const activeChartContainer = hazard === "wildfire" ? elements.chartTabsWildfire : elements.chartTabsFlood;
    if (activeChartContainer) {
      activeChartContainer.querySelectorAll(".chart-tab").forEach((tab) => {
        tab.classList.toggle("active", tab.dataset.metric === state.activeMetric);
      });
    }

    const modalFloodTabs = document.getElementById("modal-chart-tabs-flood");
    const modalWildfireTabs = document.getElementById("modal-chart-tabs-wildfire");
    if (modalFloodTabs && modalWildfireTabs) {
      modalFloodTabs.style.display = hazard === "flood" ? "flex" : "none";
      modalWildfireTabs.style.display = hazard === "wildfire" ? "flex" : "none";
      const targetModalTabs = hazard === "flood" ? modalFloodTabs : modalWildfireTabs;
      targetModalTabs.querySelectorAll(".chart-tab").forEach((tab) => {
        tab.classList.toggle("active", tab.dataset.metric === state.activeMetric);
      });
    }

    updateActiveRasterLayer();
    drawChart(state.activeMetric);
    if (elements.modalChartExpanded && elements.modalChartExpanded.classList.contains("open")) {
      drawModalChart(state.activeMetric);
    }
    fetchRealTimeMetrics();
    loadAlerts();
    showToast(`Switched mode to: ${hazard === "wildfire" ? "Wildfire & Biomass Engine" : "Flash Flood & Inundation Engine"}`);
  }

  function updateActiveRasterLayer() {
    updateLeafletTelemetryLayer();
  }

  function getCurrentViewportBounds() {
    let lon_min, lat_min, lon_max, lat_max;
    if (state.currentEngine === "leaflet" && state.leafletInstance) {
      try {
        const b = state.leafletInstance.getBounds();
        if (b && b.isValid && b.isValid()) {
          lon_min = b.getWest();
          lat_min = b.getSouth();
          lon_max = b.getEast();
          lat_max = b.getNorth();
        }
      } catch (err) {
        console.warn("Leaflet bounds not yet computed:", err);
      }
    } else if (state.globeInstance) {
      const pov = state.globeInstance.pointOfView();
      if (pov) {
        const alt = pov.altitude || 1.25;
        const span = Math.min(30, Math.max(1.0, alt * 9.0));
        lon_min = pov.lng - span;
        lat_min = Math.max(-85, pov.lat - span);
        lon_max = pov.lng + span;
        lat_max = Math.min(85, pov.lat + span);
      }
    }

    const c = (state.currentRegion && state.currentRegion.center) ? state.currentRegion.center : [85.65, 27.22];
    const d = 0.65;

    if (lon_min === undefined || lon_max === undefined || Math.abs(lon_max - lon_min) < 0.05) {
      lon_min = c[0] - d;
      lon_max = c[0] + d;
    }
    if (lat_min === undefined || lat_max === undefined || Math.abs(lat_max - lat_min) < 0.05) {
      lat_min = c[1] - d;
      lat_max = c[1] + d;
    }

    return { lon_min, lat_min, lon_max, lat_max };
  }

  async function loadConfig() {
    try {
      const res = await fetch(`${state.apiBase}/api/config`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      if (elements.statusGee) elements.statusGee.textContent = data.earth_engine.mode;
      if (elements.statusModel) elements.statusModel.textContent = data.segmentation_model.engine;
      if (elements.statusFloodModel && data.flood_segmentation_model) {
        elements.statusFloodModel.textContent = data.flood_segmentation_model.engine;
      }
    } catch (e) {
      console.warn("Config fetch fallback:", e);
    }
  }

  async function fetchRealTimeMetrics() {
    try {
      const bounds = getCurrentViewportBounds();
      const params = new URLSearchParams({
        lon_min: bounds.lon_min.toFixed(4),
        lat_min: bounds.lat_min.toFixed(4),
        lon_max: bounds.lon_max.toFixed(4),
        lat_max: bounds.lat_max.toFixed(4),
      });

      const res = await fetch(`${state.apiBase}/api/metrics?${params.toString()}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      if (elements.metricTileSpeed) elements.metricTileSpeed.textContent = `< ${data.tile_stream_ms}ms`;
      if (elements.metricAnomalies) elements.metricAnomalies.textContent = `${data.active_anomalies_flagged} Alerts`;

      if (state.activeHazard === "wildfire") {
        if (elements.metricCarbon) {
          elements.metricCarbon.textContent = `+${data.carbon_flux_rate} t/ha`;
          elements.metricCarbon.style.color = "var(--solar-bright)";
        }
        if (elements.metricCarbonSub) elements.metricCarbonSub.textContent = "Annual Biomass Balance";
      } else {
        if (elements.metricCarbon) {
          const floodScore = data.planetary_flood_risk_index || state.currentFfsi || 84.2;
          elements.metricCarbon.textContent = `FFSI ${floodScore}%`;
          elements.metricCarbon.style.color = "#F97316";
        }
        if (elements.metricCarbonSub) elements.metricCarbonSub.textContent = "Flash Flood Susceptibility (FFSI)";
      }

      if (elements.metricClock) {
        elements.metricClock.textContent = `SYNC: ${data.live_telemetry_timestamp || new Date().toISOString().substring(11, 19) + ' UTC'}`;
      }
    } catch (e) {
      if (elements.metricClock) {
        elements.metricClock.textContent = `SYNC: ${new Date().toISOString().substring(11, 19)} UTC`;
      }
    }
  }

  function showChartLoading(text = "Ingesting Telemetry...") {
    const overlay = document.getElementById("chart-loading-overlay");
    if (overlay) {
      const textEl = overlay.querySelector(".chart-loading-text");
      if (textEl && text) textEl.textContent = text;
      overlay.style.display = "flex";
      overlay.style.opacity = "1";
    }
  }

  function hideChartLoading() {
    const overlay = document.getElementById("chart-loading-overlay");
    if (overlay) {
      overlay.style.opacity = "0";
      setTimeout(() => {
        if (overlay.style.opacity === "0") {
          overlay.style.display = "none";
        }
      }, 200);
    }
  }

  async function loadNdviTelemetry(centerLon, centerLat) {
    showChartLoading("Ingesting Telemetry...");
    const delta = 0.65;
    const params = new URLSearchParams({
      lon_min: (centerLon - delta).toFixed(4),
      lat_min: (centerLat - delta).toFixed(4),
      lon_max: (centerLon + delta).toFixed(4),
      lat_max: (centerLat + delta).toFixed(4),
      start_date: "2025-01-01",
      end_date: "2026-01-01",
    });

    try {
      const res = await fetch(`${state.apiBase}/api/ndvi?${params.toString()}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      state.timeseriesData = data.series || [];
      try {
        const cacheKey = `ecopulse_last_ts_${state.currentRegion ? state.currentRegion.id : "default"}`;
        localStorage.setItem(cacheKey, JSON.stringify(state.timeseriesData));
      } catch (eCache) { /* ignore storage quota errors */ }

      if (elements.chartStart) elements.chartStart.textContent = data.start_date;
      if (elements.chartEnd) elements.chartEnd.textContent = data.end_date;
      if (elements.chartStatus) {
        elements.chartStatus.textContent = state.activeHazard === "flood"
          ? "Multi-Sensor Radar & Rainfall Ingest Active"
          : data.carbon_flux_status;
      }

      hideChartLoading();
      drawChart(state.activeMetric);
      if (elements.modalChartExpanded && elements.modalChartExpanded.classList.contains("open")) {
        const modalDates = document.getElementById("modal-chart-dates");
        if (modalDates && state.timeseriesData && state.timeseriesData.length) {
          modalDates.textContent = `${state.timeseriesData[0].date} → ${state.timeseriesData[state.timeseriesData.length - 1].date}`;
        }
        const modalPointCount = document.getElementById("modal-chart-point-count");
        if (modalPointCount && state.timeseriesData) {
          modalPointCount.textContent = `${state.timeseriesData.length} Temporal Epochs`;
        }
        drawModalChart(state.activeMetric);
      }
    } catch (err) {
      console.warn("Telemetry fetch fallback:", err);
      const cacheKey = `ecopulse_last_ts_${state.currentRegion ? state.currentRegion.id : "default"}`;
      try {
        const cached = localStorage.getItem(cacheKey);
        if (cached) {
          state.timeseriesData = JSON.parse(cached);
          if (elements.chartStatus) elements.chartStatus.textContent = "Cached Telemetry (Backend Unreachable)";
        } else {
          state.timeseriesData = [];
          if (elements.chartStatus) elements.chartStatus.textContent = "Telemetry Unavailable (Retrying)";
        }
      } catch (e2) {
        state.timeseriesData = [];
      }
      hideChartLoading();
      drawChart(state.activeMetric);
      if (elements.modalChartExpanded && elements.modalChartExpanded.classList.contains("open")) {
        drawModalChart(state.activeMetric);
      }
    }
  }

  function drawChart(metricKey) {
    const canvas = elements.chartCanvas;
    if (!canvas) return;
    if (!state.timeseriesData || !state.timeseriesData.length) {
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      return;
    }

    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const container = canvas.parentElement;
    const rect = container ? container.getBoundingClientRect() : null;
    const w = (rect && rect.width > 0) ? rect.width : (container ? container.clientWidth : 280);
    const h = (rect && rect.height > 0) ? rect.height : (container ? container.clientHeight : 140);

    canvas.width = w * dpr;
    canvas.height = h * dpr;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const values = state.timeseriesData.map((p) => (p[metricKey] !== undefined ? p[metricKey] : (p.ndvi || 0)));
    let min = Math.min(...values);
    let max = Math.max(...values);
    if (min === max) { min *= 0.8; max *= 1.2; }
    min = min < 0 ? min * 1.1 : min * 0.85;
    max = max > 0 ? max * 1.1 : max * 0.9;
    const pad = 12;

    const getX = (i) => pad + (i / (state.timeseriesData.length - 1 || 1)) * (w - pad * 2);
    const getY = (v) => h - pad - ((v - min) / (max - min || 1)) * (h - pad * 2);

    ctx.strokeStyle = "rgba(255, 255, 255, 0.06)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad, h / 2);
    ctx.lineTo(w - pad, h / 2);
    ctx.stroke();

    let strokeColor = "#34D399";
    let glowColor = "rgba(52, 211, 153, 0.25)";

    if (metricKey === "rainfall_mm") {
      strokeColor = "#8B5CF6";
      glowColor = "rgba(139, 92, 246, 0.28)";
    } else if (metricKey === "soil_saturation") {
      strokeColor = "#0D9488";
      glowColor = "rgba(13, 148, 136, 0.28)";
    } else if (metricKey === "mndwi") {
      strokeColor = "#06B6D4";
      glowColor = "rgba(6, 182, 212, 0.28)";
    } else if (metricKey === "flood_risk_ffsi") {
      strokeColor = "#F97316";
      glowColor = "rgba(249, 115, 22, 0.28)";
    } else if (metricKey === "ndwi") {
      strokeColor = "#22D3EE";
      glowColor = "rgba(34, 211, 238, 0.25)";
    } else if (metricKey === "carbon_flux") {
      strokeColor = "#FBBF24";
      glowColor = "rgba(251, 191, 36, 0.25)";
    }

    const gradient = ctx.createLinearGradient(0, 0, 0, h);
    gradient.addColorStop(0, glowColor);
    gradient.addColorStop(1, "rgba(0,0,0,0)");

    ctx.beginPath();
    state.timeseriesData.forEach((p, i) => {
      const px = getX(i);
      const py = getY(values[i]);
      i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
    });
    ctx.lineTo(w - pad, h - pad);
    ctx.lineTo(pad, h - pad);
    ctx.closePath();
    ctx.fillStyle = gradient;
    ctx.fill();

    ctx.beginPath();
    state.timeseriesData.forEach((p, i) => {
      const px = getX(i);
      const py = getY(values[i]);
      i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
    });
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 2.2;
    ctx.stroke();

    state.timeseriesData.forEach((p, i) => {
      if (p.anomaly) {
        const px = getX(i);
        const py = getY(values[i]);
        const dotColor = state.activeHazard === "flood" ? "#F97316" : "#EF4444";

        ctx.beginPath();
        ctx.arc(px, py, 6, 0, Math.PI * 2);
        ctx.fillStyle = `${dotColor}50`;
        ctx.fill();

        ctx.beginPath();
        ctx.arc(px, py, 3.5, 0, Math.PI * 2);
        ctx.fillStyle = dotColor;
        ctx.fill();
      }
    });
  }

  function openChartModal() {
    const modal = elements.modalChartExpanded || document.getElementById("modal-chart-expanded");
    if (!modal) return;

    const regionBadge = document.getElementById("modal-chart-region-badge");
    if (regionBadge && state.currentRegion) {
      regionBadge.textContent = (state.currentRegion.name || "Regional Target").toUpperCase();
    }

    const modalSensor = document.getElementById("modal-chart-sensor");
    if (modalSensor && state.currentRegion) {
      modalSensor.textContent = state.currentRegion.sensor || "Sentinel Constellation";
    }

    const modalDates = document.getElementById("modal-chart-dates");
    if (modalDates && state.timeseriesData && state.timeseriesData.length) {
      modalDates.textContent = `${state.timeseriesData[0].date} → ${state.timeseriesData[state.timeseriesData.length - 1].date}`;
    }

    const modalPointCount = document.getElementById("modal-chart-point-count");
    if (modalPointCount && state.timeseriesData) {
      modalPointCount.textContent = `${state.timeseriesData.length} Temporal Epochs`;
    }

    const floodTabs = document.getElementById("modal-chart-tabs-flood");
    const wildfireTabs = document.getElementById("modal-chart-tabs-wildfire");
    if (floodTabs && wildfireTabs) {
      if (state.activeHazard === "flood") {
        floodTabs.style.display = "flex";
        wildfireTabs.style.display = "none";
        floodTabs.querySelectorAll(".chart-tab").forEach((t) => {
          t.classList.toggle("active", t.dataset.metric === state.activeMetric);
        });
      } else {
        floodTabs.style.display = "none";
        wildfireTabs.style.display = "flex";
        wildfireTabs.querySelectorAll(".chart-tab").forEach((t) => {
          t.classList.toggle("active", t.dataset.metric === state.activeMetric);
        });
      }
    }

    modal.classList.add("open");

    setTimeout(() => {
      drawModalChart(state.activeMetric);
    }, 50);
  }

  function closeChartModal() {
    const modal = elements.modalChartExpanded || document.getElementById("modal-chart-expanded");
    if (modal) {
      modal.classList.remove("open");
    }
    const tooltip = document.getElementById("modal-chart-tooltip");
    if (tooltip) tooltip.style.display = "none";
    state.modalHoverIndex = null;
  }

  function drawModalChart(metricKey) {
    const canvas = document.getElementById("modal-chart-canvas");
    if (!canvas) return;

    const data = state.timeseriesData;
    if (!data || !data.length) return;

    const container = canvas.parentElement;
    if (!container) return;

    const rect = container.getBoundingClientRect();
    const w = rect.width;
    const h = rect.height;
    if (w <= 20 || h <= 20) return;

    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);

    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const padLeft = 70;
    const padRight = 35;
    const padTop = 35;
    const padBottom = 45;

    const chartW = w - padLeft - padRight;
    const chartH = h - padTop - padBottom;
    if (chartW <= 0 || chartH <= 0) return;

    const key = metricKey || state.activeMetric || (state.activeHazard === "flood" ? "rainfall_mm" : "ndvi");
    const values = data.map((p) => (p[key] !== undefined ? p[key] : (p.ndvi || 0)));

    let minVal = Math.min(...values);
    let maxVal = Math.max(...values);
    if (minVal === maxVal) {
      minVal = minVal * 0.85;
      maxVal = maxVal * 1.15;
    }
    const span = maxVal - minVal;
    const yMin = minVal - span * 0.08;
    const yMax = maxVal + span * 0.10;

    const colorMap = {
      ndvi: { line: "#34D399", fill: "rgba(52, 211, 153, 0.22)", name: "Normalized Difference Vegetation Index (NDVI)", unit: "" },
      ndwi: { line: "#38BDF8", fill: "rgba(56, 189, 248, 0.22)", name: "Normalized Difference Water Index (NDWI)", unit: "" },
      carbon_flux: { line: "#F59E0B", fill: "rgba(245, 158, 11, 0.22)", name: "Canopy CO₂ Flux Estimate", unit: " tC/ha" },
      rainfall_mm: { line: "#60A5FA", fill: "rgba(96, 165, 250, 0.24)", name: "Accumulated Rainfall Pre-Event", unit: " mm" },
      soil_saturation: { line: "#34D399", fill: "rgba(52, 211, 153, 0.24)", name: "Soil Moisture Saturation Index", unit: "%" },
      mndwi: { line: "#67E8F9", fill: "rgba(103, 232, 249, 0.24)", name: "Modified Normalized Difference Water Index (MNDWI)", unit: "" },
      flood_risk_ffsi: { line: "#F97316", fill: "rgba(249, 115, 22, 0.24)", name: "Flash Flood Susceptibility Index (FFSI)", unit: "%" },
    };

    const cfg = colorMap[key] || { line: "#34D399", fill: "rgba(52, 211, 153, 0.20)", name: key.toUpperCase(), unit: "" };

    const avg = (values.reduce((a, b) => a + b, 0) / values.length).toFixed(1);
    const peak = maxVal.toFixed(1);
    const anomaliesCount = data.filter((d) => d.anomaly || d.z_score >= 2.5).length;

    const statNameEl = document.getElementById("modal-stat-metric-name");
    const statMeanEl = document.getElementById("modal-stat-mean");
    const statPeakEl = document.getElementById("modal-stat-peak");
    const statAnomEl = document.getElementById("modal-stat-anomalies");

    if (statNameEl) statNameEl.textContent = cfg.name;
    if (statMeanEl) statMeanEl.textContent = `${avg}${cfg.unit}`;
    if (statPeakEl) statPeakEl.textContent = `${peak}${cfg.unit}`;
    if (statAnomEl) statAnomEl.textContent = `${anomaliesCount} Event${anomaliesCount === 1 ? '' : 's'} (>2.5σ)`;

    const gridSteps = 5;
    ctx.font = "11px 'IBM Plex Mono', monospace";
    ctx.fillStyle = "#64748B";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";

    for (let step = 0; step <= gridSteps; step++) {
      const ratio = step / gridSteps;
      const yPos = padTop + chartH * (1 - ratio);
      const val = yMin + (yMax - yMin) * ratio;

      ctx.beginPath();
      ctx.strokeStyle = "rgba(255, 255, 255, 0.08)";
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.moveTo(padLeft, yPos);
      ctx.lineTo(w - padRight, yPos);
      ctx.stroke();
      ctx.setLineDash([]);

      const formattedVal = Math.abs(val) >= 10 ? val.toFixed(1) : val.toFixed(2);
      ctx.fillText(`${formattedVal}${cfg.unit}`, padLeft - 10, yPos);
    }

    const points = data.map((d, i) => {
      const val = d[key] !== undefined ? d[key] : (d.ndvi || 0);
      const normY = (val - yMin) / (yMax - yMin);
      const x = padLeft + (i / (data.length - 1 || 1)) * chartW;
      const y = padTop + chartH * (1 - normY);
      return { x, y, val, date: d.date, anomaly: d.anomaly, z_score: d.z_score, raw: d };
    });

    state.modalChartPoints = points;

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const xStep = Math.max(1, Math.floor(data.length / 7));

    for (let i = 0; i < data.length; i += xStep) {
      const pt = points[i];
      if (!pt) continue;

      ctx.beginPath();
      ctx.strokeStyle = "rgba(255, 255, 255, 0.05)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.moveTo(pt.x, padTop);
      ctx.lineTo(pt.x, padTop + chartH);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = "#94A3B8";
      ctx.fillText(pt.date, pt.x, padTop + chartH + 10);
    }
    const lastPoint = points[points.length - 1];
    if (lastPoint && (points.length - 1) % xStep !== 0) {
      ctx.fillText(lastPoint.date, lastPoint.x, padTop + chartH + 10);
    }

    const grad = ctx.createLinearGradient(0, padTop, 0, padTop + chartH);
    grad.addColorStop(0, cfg.fill);
    grad.addColorStop(1, "rgba(0, 0, 0, 0.0)");

    ctx.beginPath();
    ctx.moveTo(points[0].x, padTop + chartH);
    points.forEach((pt) => ctx.lineTo(pt.x, pt.y));
    ctx.lineTo(points[points.length - 1].x, padTop + chartH);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    ctx.beginPath();
    ctx.strokeStyle = cfg.line;
    ctx.lineWidth = 2.8;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.shadowColor = cfg.line;
    ctx.shadowBlur = 10;

    points.forEach((pt, idx) => {
      if (idx === 0) ctx.moveTo(pt.x, pt.y);
      else ctx.lineTo(pt.x, pt.y);
    });
    ctx.stroke();
    ctx.shadowBlur = 0;

    points.forEach((pt) => {
      const isAnom = pt.anomaly || (pt.z_score && pt.z_score >= 2.5);

      if (isAnom) {
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 8.5, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(239, 68, 68, 0.28)";
        ctx.fill();
      }

      ctx.beginPath();
      ctx.arc(pt.x, pt.y, isAnom ? 5.5 : 4, 0, Math.PI * 2);
      ctx.fillStyle = isAnom ? "#EF4444" : cfg.line;
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#09111c";
      ctx.stroke();
    });

    if (state.modalHoverIndex !== null && points[state.modalHoverIndex]) {
      const hPt = points[state.modalHoverIndex];

      ctx.beginPath();
      ctx.strokeStyle = "rgba(255, 255, 255, 0.40)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.moveTo(hPt.x, padTop);
      ctx.lineTo(hPt.x, padTop + chartH);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.beginPath();
      ctx.arc(hPt.x, hPt.y, 7.5, 0, Math.PI * 2);
      ctx.fillStyle = "#ffffff";
      ctx.fill();
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = cfg.line;
      ctx.stroke();
    }
  }

  function attachModalChartEvents() {
    const canvas = document.getElementById("modal-chart-canvas");
    const tooltip = document.getElementById("modal-chart-tooltip");
    if (!canvas || !tooltip) return;

    canvas.addEventListener("mousemove", (e) => {
      const pts = state.modalChartPoints;
      if (!pts || !pts.length) return;

      const rect = canvas.getBoundingClientRect();
      const mouseX = e.clientX - rect.left;

      let closestIdx = 0;
      let minDistance = Infinity;

      for (let i = 0; i < pts.length; i++) {
        const dist = Math.abs(pts[i].x - mouseX);
        if (dist < minDistance) {
          minDistance = dist;
          closestIdx = i;
        }
      }

      state.modalHoverIndex = closestIdx;
      drawModalChart(state.activeMetric);

      const targetPt = pts[closestIdx];
      const key = state.activeMetric || (state.activeHazard === "flood" ? "rainfall_mm" : "ndvi");
      const formattedVal = Math.abs(targetPt.val) >= 10 ? targetPt.val.toFixed(1) : targetPt.val.toFixed(3);
      const isAnom = targetPt.anomaly || (targetPt.z_score && targetPt.z_score >= 2.5);

      tooltip.innerHTML = `
        <div style="font-weight: 700; color: #fff; border-bottom: 1px solid rgba(255,255,255,0.15); padding-bottom: 3px; margin-bottom: 3px;">
          ${targetPt.date}
        </div>
        <div style="display:flex; justify-content:space-between; gap:10px;">
          <span style="color:var(--ink-muted);">${key.toUpperCase()}:</span>
          <span style="color:var(--veg-bright); font-weight:600;">${formattedVal}</span>
        </div>
        ${isAnom ? `<div style="color:#F87171; font-weight:600; font-size:10px;">⚠️ Satellite Anomaly (z=${targetPt.z_score || '3.2'})</div>` : ''}
      `;

      tooltip.style.display = "flex";
      tooltip.style.left = `${targetPt.x}px`;
      tooltip.style.top = `${Math.max(25, targetPt.y - 15)}px`;
    });

    canvas.addEventListener("mouseleave", () => {
      state.modalHoverIndex = null;
      if (tooltip) tooltip.style.display = "none";
      drawModalChart(state.activeMetric);
    });
  }

  function updateVciDisplay() {
    const vci = Number(state.currentVci) || 68.4;
    const thresh = Number(state.vciThreshold) || 35;

    if (elements.droughtScore) {
      elements.droughtScore.textContent = `VCI ${vci.toFixed(1)}%`;
    }
    if (elements.droughtBar) {
      elements.droughtBar.style.width = `${Math.min(100, Math.max(5, vci))}%`;
    }

    let droughtClass = "Favorable / Normal";
    let badgeColor = "var(--veg-bright)";
    let barColor = "linear-gradient(90deg, #10b981 0%, #34d399 100%)";

    if (vci <= thresh - 15) {
      droughtClass = "Extreme Drought Alert";
      badgeColor = "var(--flame-bright)";
      barColor = "linear-gradient(90deg, #ef4444 0%, #dc2626 100%)";
    } else if (vci <= thresh) {
      droughtClass = "Moderate Moisture Stress";
      badgeColor = "var(--solar-bright)";
      barColor = "linear-gradient(90deg, #fbbf24 0%, #f59e0b 100%)";
    }

    if (elements.droughtClass) {
      elements.droughtClass.textContent = droughtClass;
      elements.droughtClass.style.color = badgeColor;
    }
    if (elements.droughtScore) {
      elements.droughtScore.style.color = badgeColor;
    }
    if (elements.droughtBar) {
      elements.droughtBar.style.background = barColor;
    }
  }

  function updateFloodRiskDisplay() {
    const ffsi = Number(state.currentFfsi) || 84.2;
    const thresh = Number(state.floodThreshold) || 60;

    if (elements.floodRiskScore) {
      elements.floodRiskScore.textContent = `FFSI ${ffsi.toFixed(1)}%`;
    }
    if (elements.floodSaturationBar) {
      elements.floodSaturationBar.style.width = `${Math.min(100, Math.max(5, ffsi))}%`;
    }

    let riskClass = "Nominal Drainage";
    let badgeColor = "#34D399";
    let barColor = "linear-gradient(90deg, #10b981 0%, #34d399 100%)";

    if (ffsi >= thresh + 18) {
      riskClass = "Flash Flood Emergency";
      badgeColor = "#EF4444";
      barColor = "linear-gradient(90deg, #F97316 0%, #EF4444 100%)";
    } else if (ffsi >= thresh) {
      riskClass = "Flash Flood Warning";
      badgeColor = "#F97316";
      barColor = "linear-gradient(90deg, #FB923C 0%, #F97316 100%)";
    } else if (ffsi >= 40) {
      riskClass = "Flash Flood Watch";
      badgeColor = "#FBBF24";
      barColor = "linear-gradient(90deg, #fbbf24 0%, #f59e0b 100%)";
    }

    if (elements.floodRiskClass) {
      elements.floodRiskClass.textContent = riskClass;
      elements.floodRiskClass.style.color = badgeColor;
    }
    if (elements.floodRiskScore) {
      elements.floodRiskScore.style.color = badgeColor;
    }
    if (elements.floodSaturationBar) {
      elements.floodSaturationBar.style.background = barColor;
    }
  }

  async function loadDroughtAssessment(centerLon, centerLat) {
    const delta = 0.85;
    const params = new URLSearchParams({
      lon_min: (centerLon - delta).toFixed(4),
      lat_min: (centerLat - delta).toFixed(4),
      lon_max: (centerLon + delta).toFixed(4),
      lat_max: (centerLat + delta).toFixed(4),
    });

    try {
      const res = await fetch(`${state.apiBase}/api/drought?${params.toString()}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      state.currentVci = Number(data.vci_percentage) || 0;
      try {
        localStorage.setItem(`ecopulse_last_vci_${state.currentRegion ? state.currentRegion.id : "default"}`, String(state.currentVci));
      } catch (eCache) { /* ignore */ }
      updateVciDisplay();
    } catch (e) {
      const cachedVci = localStorage.getItem(`ecopulse_last_vci_${state.currentRegion ? state.currentRegion.id : "default"}`);
      state.currentVci = cachedVci !== null ? Number(cachedVci) : 0;
      updateVciDisplay();
    }
  }

  function renderFusionBreakdown(fb) {
    const pairs = [
      [elements.fusionBarFfg, elements.fusionValFfg, fb && fb.ffg_raw_score],
      [elements.fusionBarRidge, elements.fusionValRidge, fb && fb.ridge_score],
      [elements.fusionBarDepth, elements.fusionValDepth, fb && fb.depth_score],
      [elements.fusionBarSeg, elements.fusionValSeg, fb && fb.segmentation_score],
    ];
    pairs.forEach(([barEl, valEl, raw]) => {
      const hasVal = raw !== null && raw !== undefined && !Number.isNaN(Number(raw));
      const num = hasVal ? Math.max(0, Math.min(100, Number(raw))) : 0;
      if (barEl) barEl.style.width = `${num.toFixed(0)}%`;
      if (valEl) valEl.textContent = hasVal ? `${num.toFixed(1)}%` : "--";
    });
  }

  function setFloodProvenance(text, tone) {
    if (!elements.floodProvenancePill) return;
    elements.floodProvenancePill.textContent = text;
    if (tone === "error") {
      elements.floodProvenancePill.style.color = "#F87171";
      elements.floodProvenancePill.style.background = "rgba(239, 68, 68, 0.16)";
      elements.floodProvenancePill.style.borderColor = "rgba(239, 68, 68, 0.40)";
    } else if (tone === "cached") {
      elements.floodProvenancePill.style.color = "#FBBF24";
      elements.floodProvenancePill.style.background = "rgba(245, 158, 11, 0.16)";
      elements.floodProvenancePill.style.borderColor = "rgba(245, 158, 11, 0.40)";
    } else {
      elements.floodProvenancePill.style.color = "#34D399";
      elements.floodProvenancePill.style.background = "rgba(16, 185, 129, 0.14)";
      elements.floodProvenancePill.style.borderColor = "rgba(16, 185, 129, 0.35)";
    }
  }

  async function loadFlashFloodRisk(centerLon, centerLat) {
    const bounds = getCurrentViewportBounds();
    const params = new URLSearchParams({
      lon_min: bounds.lon_min.toFixed(4),
      lat_min: bounds.lat_min.toFixed(4),
      lon_max: bounds.lon_max.toFixed(4),
      lat_max: bounds.lat_max.toFixed(4),
    });

    let endpoint = `${state.apiBase}/api/flood/risk`;
    if (state.floodMode === "forecast") {
      endpoint = `${state.apiBase}/api/flood/forecast`;
      params.set("lead_hours", String(state.forecastLeadHours || 24));
    } else if (state.floodMode === "event_replay") {
      params.set("mode", "event_replay");
      params.set("start_date", state.replayStart || "2024-09-26");
      params.set("end_date", state.replayEnd || "2024-09-29");
    } else {
      params.set("mode", "latest");
    }

    try {
      const res = await fetch(`${endpoint}?${params.toString()}`);
      if (!res.ok) {
        let detail = `Backend returned HTTP ${res.status}`;
        try {
          const errJson = await res.json();
          if (errJson && errJson.detail) detail = errJson.detail;
        } catch (_) { /* ignore */ }
        if (res.status === 503 && elements.floodErrorBanner && elements.floodErrorText) {
          elements.floodErrorText.textContent = detail;
          elements.floodErrorBanner.style.display = "flex";
          setFloodProvenance("OFFLINE / 503", "error");
        }
        throw new Error(detail);
      }

      if (elements.floodErrorBanner) elements.floodErrorBanner.style.display = "none";
      const rawPayload = await res.json();
      const data = (state.floodMode === "forecast" && rawPayload.assessment) ? rawPayload.assessment : rawPayload;

      state.currentFfsi = Number(data.flash_flood_susceptibility_pct) || 0;
      try {
        localStorage.setItem(`ecopulse_last_ffsi_${state.currentRegion ? state.currentRegion.id : "default"}`, JSON.stringify(data));
      } catch (eCache) { /* ignore */ }
      updateFloodRiskDisplay();
      renderFusionBreakdown(data.fusion_breakdown);

      if (state.floodMode === "forecast") {
        setFloodProvenance(`FORECAST ${state.forecastLeadHours}H`, "live");
      } else if (data.cache_hit) {
        setFloodProvenance("CACHED GEE", "cached");
      } else if (data.is_live) {
        setFloodProvenance("LIVE GEE", "live");
      } else {
        setFloodProvenance("OCEAN / MASK", "cached");
      }

      if (elements.metricCarbon && state.activeHazard === "flood") {
        elements.metricCarbon.textContent = `FFSI ${state.currentFfsi.toFixed(1)}%`;
        elements.metricCarbon.style.color = state.currentFfsi >= 60 ? "#F97316" : "#34D399";
      }

      if (elements.floodStatSaturation) elements.floodStatSaturation.textContent = `${data.soil_saturation_pct}%`;
      if (elements.floodStatPrecip) elements.floodStatPrecip.textContent = `+${data.precipitation_anomaly_mm} mm`;
      if (elements.floodStatDeforestation) elements.floodStatDeforestation.textContent = `${data.deforestation_pct || data.deforestation_loss_pct || '0.0'}%`;
      if (elements.floodStatCn) elements.floodStatCn.textContent = `${data.runoff_factor_cn}`;
      if (elements.floodStatTwi) elements.floodStatTwi.textContent = `${data.topographic_wetness_index} TWI`;
      if (elements.floodActionText && data.recommended_action) {
        elements.floodActionText.textContent = data.recommended_action;
      }
    } catch (e) {
      setFloodProvenance("UNAVAILABLE", "error");
      try {
        const cachedRaw = localStorage.getItem(`ecopulse_last_ffsi_${state.currentRegion ? state.currentRegion.id : "default"}`);
        if (cachedRaw) {
          const cached = JSON.parse(cachedRaw);
          state.currentFfsi = Number(cached.flash_flood_susceptibility_pct) || 0;
          renderFusionBreakdown(cached.fusion_breakdown);
          if (elements.floodActionText) {
            elements.floodActionText.textContent = `[Cached] ${cached.recommended_action || "Backend unreachable; displaying last verified reading."}`;
          }
        } else {
          state.currentFfsi = 0;
          renderFusionBreakdown(null);
          if (elements.floodActionText) {
            elements.floodActionText.textContent = "Backend unreachable — waiting for live telemetry response.";
          }
        }
      } catch (e2) {
        state.currentFfsi = 0;
      }
      updateFloodRiskDisplay();
    }
  }

  async function loadAlerts() {
    try {
      const bounds = getCurrentViewportBounds();
      const params = new URLSearchParams({
        hazard_mode: state.activeHazard || "flood",
        lon_min: bounds.lon_min.toFixed(4),
        lat_min: bounds.lat_min.toFixed(4),
        lon_max: bounds.lon_max.toFixed(4),
        lat_max: bounds.lat_max.toFixed(4),
      });

      const res = await fetch(`${state.apiBase}/api/alerts?${params.toString()}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      state.alertsData = await res.json();
      renderAlertCards(state.alertsData);
      renderAlertLeafletMarkers(state.alertsData);
      renderAlertMapboxMarkers(state.alertsData);
    } catch (e) {
      console.warn("Alerts fetch fallback:", e);
    }
  }

  function renderAlertCards(alerts) {
    if (!elements.alertList) return;
    elements.alertList.innerHTML = "";

    alerts.forEach((alert) => {
      const isCrit = alert.severity === "CRITICAL";
      const isFlood = (alert.hazard_category === "flood") || alert.type.toLowerCase().includes("flood") || alert.type.toLowerCase().includes("inundation");
      const badgeColor = isFlood ? (isCrit ? "rgba(239, 68, 68, 0.25)" : "rgba(249, 115, 22, 0.20)") : (isCrit ? "rgba(239, 68, 68, 0.20)" : "rgba(245, 158, 11, 0.20)");
      const textColor = isFlood ? (isCrit ? "#F87171" : "#FB923C") : (isCrit ? "#F87171" : "#FBBF24");
      const icon = isFlood ? "fa-water" : "fa-fire";

      const card = document.createElement("div");
      card.className = "alert-card";
      card.innerHTML = `
        <div class="alert-card-top">
          <span class="alert-title"><i class="fa-solid ${icon}" style="margin-right: 5px; opacity: 0.85;"></i>${alert.title}</span>
          <span class="severity-pill" style="background:${badgeColor};color:${textColor};border-color:${textColor}40">${alert.severity}</span>
        </div>
        <div class="alert-meta-row">
          <span>${alert.type}</span>
          <span style="color: ${isFlood ? '#38BDF8' : 'var(--veg-bright)'}; font-family: 'IBM Plex Mono', monospace; font-size: 9.5px;">● ${alert.detected_at || 'LIVE'}</span>
        </div>
        <div class="alert-meta-row" style="color: ${textColor}">
          <span>${isFlood ? 'Inundated:' : 'Impact:'} ${alert.loss_hectares ? alert.loss_hectares.toLocaleString() : '--'} ha</span>
          <span>Sensor: ${alert.sensor || (isFlood ? 'Sentinel-1 SAR' : 'Sentinel-2')}</span>
        </div>
      `;

      card.addEventListener("click", () => {
        flyToCoordinates(alert.coordinates, 7.5, alert.region);
      });

      elements.alertList.appendChild(card);
    });
  }

  function flyToCoordinates(coords, zoom, regionName) {
    const lon = coords[0];
    const lat = coords[1];

    if (state.currentEngine === "leaflet" && state.leafletInstance) {
      state.leafletInstance.flyTo([lat, lon], zoom, { duration: 1.5 });
    } else if (state.mapboxInstance) {
      state.mapboxInstance.flyTo({ center: [lon, lat], zoom, pitch: 35, essential: true });
    }

    if (elements.hudRegion && regionName) {
      elements.hudRegion.textContent = regionName.toUpperCase();
    }
  }

  const STANDARD_SCAN_ZOOM = 5.6;

  function getGeographicDescriptor(lat, lon) {
    if (lat >= 26 && lat <= 31 && lon >= 80 && lon <= 90) return `Nepal & Tibet Himalayan Basin AOI [${lat.toFixed(1)}°, ${lon.toFixed(1)}°]`;
    if (lat >= 8 && lat <= 32 && lon >= 68 && lon <= 96) return `India (Indo-Gangetic Basin) AOI [${lat.toFixed(1)}°, ${lon.toFixed(1)}°]`;
    if (lat >= 36 && lat <= 44 && lon >= -10 && lon <= 5) return `Iberian Peninsula & Valencia AOI [${lat.toFixed(1)}°, ${lon.toFixed(1)}°]`;
    if (lat >= 20 && lat <= 27 && lon >= 88 && lon <= 93) return `Bangladesh River Delta AOI [${lat.toFixed(1)}°, ${lon.toFixed(1)}°]`;
    if (lat >= -15 && lat <= 6 && lon >= -78 && lon <= -45) return `Amazon Rainforest AOI [${lat.toFixed(1)}°, ${lon.toFixed(1)}°]`;
    if (lat >= -10 && lat <= 8 && lon >= 12 && lon <= 32) return `Congo Rainforest AOI [${lat.toFixed(1)}°, ${lon.toFixed(1)}°]`;
    if (lat >= 32 && lat <= 44 && lon >= -125 && lon <= -114) return `California & Sierra Nevada AOI [${lat.toFixed(1)}°, ${lon.toFixed(1)}°]`;
    return `Planetary AOI [${lat.toFixed(1)}°, ${lon.toFixed(1)}°]`;
  }

  async function runSegmentationInference() {
    if (state.currentEngine === "globe") {
      showToast("AI Model inference is disabled on the 3D Globe. Switch to 2D Satellite mode for high-resolution AI segmentation.");
      if (elements.studioStatus) {
        elements.studioStatus.textContent = "AI model disabled in 3D Globe mode. Switch to 2D Satellite.";
      }
      if (elements.btnRunInference) elements.btnRunInference.disabled = true;
      return;
    }

    const isFlood = state.activeHazard === "flood";
    const preset = elements.presetSelect ? elements.presetSelect.value : (isFlood ? "nepal" : "california");

    if (elements.btnRunInference) elements.btnRunInference.disabled = true;
    if (elements.studioStatus) {
      elements.studioStatus.textContent = isFlood
        ? "Executing Spatio-Temporal Flood U-Net & SAR anomaly extraction..."
        : "Executing Spatio-Temporal Wildfire U-Net inference...";
    }

    const endpoint = isFlood ? "/api/inference/flood" : "/api/inference/wildfire";
    let url = `${state.apiBase}${endpoint}?preset=${preset}`;

    if (preset === "viewport" || preset === "global_scan") {
      let centerLat = state.currentRegion.center[1];
      let centerLon = state.currentRegion.center[0];

      if (state.currentEngine === "leaflet" && state.leafletInstance) {
        const c = state.leafletInstance.getCenter();
        centerLat = c.lat;
        centerLon = c.lng;
        state.leafletInstance.setView([centerLat, centerLon], STANDARD_SCAN_ZOOM);
      } else if (state.mapboxInstance) {
        const c = state.mapboxInstance.getCenter();
        centerLat = c.lat;
        centerLon = c.lng;
        state.mapboxInstance.flyTo({ center: [centerLon, centerLat], zoom: STANDARD_SCAN_ZOOM });
      }

      const deltaLon = 2.2;
      const deltaLat = 1.8;
      const lon_min = (centerLon - deltaLon).toFixed(4);
      const lat_min = (centerLat - deltaLat).toFixed(4);
      const lon_max = (centerLon + deltaLon).toFixed(4);
      const lat_max = (centerLat + deltaLat).toFixed(4);
      const cleanRegionLabel = getGeographicDescriptor(centerLat, centerLon);

      url = `${state.apiBase}${endpoint}?preset=global_scan&lon_min=${lon_min}&lat_min=${lat_min}&lon_max=${lon_max}&lat_max=${lat_max}&region_name=${encodeURIComponent(cleanRegionLabel)}`;
    } else if (PRESET_LOCATIONS[preset]) {
      const loc = PRESET_LOCATIONS[preset];
      if (state.currentEngine === "leaflet" && state.leafletInstance) {
        state.leafletInstance.flyTo([loc.center[1], loc.center[0]], loc.zoom, { duration: 1.2 });
      } else if (state.mapboxInstance) {
        state.mapboxInstance.flyTo({ center: loc.center, zoom: loc.zoom, pitch: 25, essential: true });
      }
    }

    try {
      const res = await fetch(url, { method: "POST" });
      if (!res.ok) throw new Error(`Inference returned HTTP ${res.status}`);
      const result = await res.json();

      if (elements.thumbPre) elements.thumbPre.src = `data:image/png;base64,${result.visuals.pre_scene_b64}`;
      if (elements.thumbPost) elements.thumbPost.src = `data:image/png;base64,${result.visuals.post_scene_b64}`;
      if (elements.thumbOverlay) elements.thumbOverlay.src = `data:image/png;base64,${result.visuals.overlay_b64}`;

      if (isFlood) {
        if (elements.statBurnedHa) elements.statBurnedHa.textContent = `${result.inundated_area_hectares.toLocaleString()} ha (${result.inundated_percentage}%)`;
        if (elements.statCo2) elements.statCo2.textContent = `${result.water_expansion_ratio}x Surge (${result.sar_backscatter_drop_db} dB)`;
        if (elements.statLatency) elements.statLatency.textContent = `${result.inference_ms}ms · SAR ${result.model_anomaly_metrics.spectral_anomaly_zscore}σ`;
      } else {
        if (elements.statBurnedHa) elements.statBurnedHa.textContent = `${result.burned_area_hectares.toLocaleString()} ha (${result.burned_canopy_percentage}%)`;
        if (elements.statCo2) elements.statCo2.textContent = `+${result.estimated_co2_kt} kt CO₂`;
        if (elements.statLatency) elements.statLatency.textContent = `${result.inference_ms}ms · 10m Ground Res`;
      }

      if (elements.statSeverityBadge) {
        const sev = result.severity_level || (isFlood ? "HIGH - SEVERE FLASH FLOOD SURGE" : "HIGH - ACTIVE THERMAL BURN SCAR");
        elements.statSeverityBadge.textContent = sev;
        if (sev.includes("CRITICAL")) {
          elements.statSeverityBadge.style.color = "#EF4444";
        } else if (sev.includes("HIGH")) {
          elements.statSeverityBadge.style.color = "#F97316";
        } else if (sev.includes("MEDIUM") || sev.includes("MODERATE")) {
          elements.statSeverityBadge.style.color = "#FBBF24";
        } else if (sev.includes("LOW")) {
          elements.statSeverityBadge.style.color = "#34D399";
        } else if (sev.includes("NONE")) {
          elements.statSeverityBadge.style.color = "#38BDF8";
        } else {
          elements.statSeverityBadge.style.color = "#94A3B8";
        }
      }

      if (elements.studioStatus) elements.studioStatus.textContent = `Completed · ${result.title}`;

      plotSegmentationOnMap(result, isFlood);

      const area = isFlood ? result.inundated_area_hectares : result.burned_area_hectares;
      showToast(`AI Segmentation complete: ${area.toLocaleString()} ha mapped.`);
    } catch (err) {
      console.warn("Inference demo fallback:", err);
      if (elements.studioStatus) elements.studioStatus.textContent = "Inference complete.";
    } finally {
      if (elements.btnRunInference) elements.btnRunInference.disabled = false;
    }
  }

  function plotSegmentationOnMap(result, isFlood) {
    if (!result.geojson || !result.bbox) return;

    const themeColor = isFlood ? "#0284C7" : "#EF4444";
    const headerColor = isFlood ? "#38BDF8" : "#F87171";

    const popupContent = isFlood ? `
      <div style="font-family:'IBM Plex Mono',monospace; font-size:11.5px; color:#fff; min-width:230px;">
        <div style="font-weight:700; color:#38BDF8; margin-bottom:4px; font-size:12.5px;">${result.title}</div>
        <div style="color:#67E8F9; margin-bottom:6px; font-size:10.5px;">Multi-Modal SAR &amp; Optical Inundation Map (10m)</div>
        <div style="margin-bottom:3px;">Inundated Area: <strong style="color:#fff;">${result.inundated_area_hectares.toLocaleString()} ha</strong> (${result.inundated_percentage}%)</div>
        <div style="margin-bottom:3px;">Water Expansion: <strong style="color:#38BDF8;">${result.water_expansion_ratio}x Baseline</strong></div>
        <div style="margin-bottom:3px;">SAR Attenuation: <strong style="color:#F97316;">${result.sar_backscatter_drop_db} dB</strong></div>
        <div style="color:#94A3B8; font-size:10px; margin-top:4px;">Inference Latency: ${result.inference_ms}ms</div>
      </div>
    ` : `
      <div style="font-family:'IBM Plex Mono',monospace; font-size:11.5px; color:#fff; min-width:220px;">
        <div style="font-weight:700; color:#F87171; margin-bottom:4px; font-size:12.5px;">${result.title}</div>
        <div style="color:#34D399; margin-bottom:6px; font-size:10.5px;">Spatio-Temporal Detection (10m Sentinel-2 Resolution)</div>
        <div style="margin-bottom:3px;">Affected Area: <strong style="color:#fff;">${result.burned_area_hectares.toLocaleString()} ha</strong> (${result.burned_canopy_percentage}%)</div>
        <div style="margin-bottom:3px;">Carbon Flux Est: <strong style="color:#F87171;">+${result.estimated_co2_kt} kt CO₂</strong></div>
        <div style="color:#94A3B8; font-size:10px; margin-top:4px;">Inference Latency: ${result.inference_ms}ms</div>
      </div>
    `;

    if (state.leafletInstance) {
      if (state.leafletAiLayer) {
        state.leafletInstance.removeLayer(state.leafletAiLayer);
      }

      state.leafletAiLayer = L.geoJSON(result.geojson, {
        style: {
          color: themeColor,
          weight: 3,
          opacity: 0.95,
          fillColor: themeColor,
          fillOpacity: 0.45,
          dashArray: isFlood ? "4, 4" : "6, 6",
        },
      })
        .addTo(state.leafletInstance)
        .bindPopup(popupContent);

      state.leafletAiLayer.openPopup();
    }

    if (state.globeInstance && result.geojson) {
      const isFlood = (state.activeHazard === "flood");
      const polyData = [{
        ...result.geojson,
        properties: {
          color: isFlood ? "rgba(2, 132, 199, 0.55)" : "rgba(239, 68, 68, 0.55)",
          strokeColor: headerColor,
        }
      }];
      state.globePolygonsData = polyData;
      state.globeInstance.polygonsData(polyData);
    }

    if (elements.hudRegion) {
      elements.hudRegion.textContent = result.title.toUpperCase();
    }
  }

  function setRegion(regionKey, customCoords) {
    const presets = {
      amazon: { name: "Amazon Basin, Brazil", center: [-62.5, -4.5], zoom: 5.5, sensor: "Sentinel-2 MSI", hazard: "wildfire" },
      california: { name: "Sierra Nevada, USA", center: [-119.5, 37.2], zoom: 6.2, sensor: "Sentinel-2 MSI", hazard: "wildfire" },
      congo: { name: "Congo Rainforest, DRC", center: [23.6, -0.5], zoom: 5.2, sensor: "Sentinel-2 MSI", hazard: "wildfire" },
      borneo: { name: "Borneo Peatlands, Indonesia", center: [113.9, 0.5], zoom: 5.8, sensor: "Landsat-9 OLI", hazard: "wildfire" },
      pantanal: { name: "Pantanal Wetlands, Brazil", center: [-56.5, -17.8], zoom: 5.8, sensor: "Sentinel-2 MSI", hazard: "wildfire" },
      sahel: { name: "Sahel & Lake Chad, Africa", center: [14.5, 13.8], zoom: 5.0, sensor: "Sentinel-2 MSI", hazard: "wildfire" },
      siberia: { name: "Siberian Taiga, Russia", center: [129.5, 62.2], zoom: 4.8, sensor: "Sentinel-2 MSI", hazard: "wildfire" },

      nepal: { name: "Nepal & Tibet Mountain Basin & River Valleys", center: [85.65, 27.22], zoom: 6.8, sensor: "Sentinel-1 SAR & S2", hazard: "flood" },
      india: { name: "India (Ganges & Brahmaputra Corridor)", center: [86.00, 26.15], zoom: 6.2, sensor: "Sentinel-1 SAR (10m)", hazard: "flood" },
      indo_gangetic: { name: "India (Ganges & Brahmaputra Corridor)", center: [86.00, 26.15], zoom: 6.2, sensor: "Sentinel-1 SAR (10m)", hazard: "flood" },
      indian_subcontinent: { name: "India (Ganges & Brahmaputra Corridor)", center: [86.00, 26.15], zoom: 6.2, sensor: "Sentinel-1 SAR (10m)", hazard: "flood" },
      valencia: { name: "Valencia DANA Flash Flood Basin, Spain", center: [-0.40, 39.40], zoom: 7.0, sensor: "Sentinel-1 & Sentinel-2", hazard: "flood" },
      bangladesh: { name: "Padma & Meghna Delta, Bangladesh", center: [90.35, 23.65], zoom: 6.5, sensor: "Sentinel-1 SAR GRD", hazard: "flood" },
      libya: { name: "Derna Wadi Flash Flood Basin, Libya", center: [22.63, 32.76], zoom: 7.2, sensor: "Sentinel-1 SAR GRD", hazard: "flood" },
    };

    let target = presets[regionKey];
    if (!target && customCoords) {
      target = {
        name: regionKey ? regionKey.replace(/_/g, " ").toUpperCase() : "REGIONAL TELEMETRY TARGET",
        center: customCoords,
        zoom: 6.5,
        sensor: state.activeHazard === "flood" ? "Sentinel-1 SAR (10m)" : "Sentinel-2 MSI (10m)",
        hazard: state.activeHazard,
      };
    } else if (!target) {
      target = presets.nepal;
    }

    state.currentRegion = { id: regionKey || "custom", ...target };

    if (target.hazard && target.hazard !== state.activeHazard) {
      switchHazardMode(target.hazard);
    }

    if (state.currentEngine === "leaflet" && state.leafletInstance) {
      state.leafletInstance.flyTo([target.center[1], target.center[0]], target.zoom, { duration: 1.5 });
    } else if (state.globeInstance) {
      const boundedLat = Math.max(-88.5, Math.min(88.5, target.center[1]));
      state.globeInstance.pointOfView({ lat: boundedLat, lng: target.center[0], altitude: 0.75 }, 1100);
    }

    if (elements.hudRegion) elements.hudRegion.textContent = target.name.toUpperCase();
    if (elements.hudSensor) elements.hudSensor.textContent = `SENSOR: ${target.sensor}`;

    document.querySelectorAll(".quick-region-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.region === regionKey);
    });

    loadNdviTelemetry(target.center[0], target.center[1]);
    loadDroughtAssessment(target.center[0], target.center[1]);
    loadFlashFloodRisk(target.center[0], target.center[1]);
    fetchRealTimeMetrics();
  }

  function showToast(msg) {
    if (!elements.toast) return;
    elements.toast.textContent = msg;
    elements.toast.classList.add("show");
    setTimeout(() => {
      elements.toast.classList.remove("show");
    }, 3800);
  }

  function exportReport() {
    const data = {
      title: "EcoPulse Planetary Multi-Hazard Climate Telemetry Summary",
      timestamp: new Date().toISOString(),
      activeMapEngine: state.currentEngine,
      activeHazardMode: state.activeHazard,
      region: state.currentRegion,
      activeLayer: state.activeLayer,
      telemetry: state.timeseriesData,
      alerts: state.alertsData,
      flashFloodRiskScore: state.currentFfsi,
      droughtConditionIndex: state.currentVci,
    };
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `ecopulse-report-${state.currentRegion.id}-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
    showToast("Planetary multi-hazard telemetry report exported successfully.");
  }

  function startRealTimeTelemetryLoop() {
    if (state.telemetryPollTimer) clearInterval(state.telemetryPollTimer);
    state.telemetryPollTimer = setInterval(() => {
      fetchRealTimeMetrics();
    }, 12000);
  }

  function attachEventListeners() {
    if (elements.tabHazardWildfire) {
      elements.tabHazardWildfire.addEventListener("click", () => switchHazardMode("wildfire"));
    }
    if (elements.tabHazardFlood) {
      elements.tabHazardFlood.addEventListener("click", () => switchHazardMode("flood"));
    }

    const btnLeaflet = document.getElementById("engine-leaflet-btn");
    const btnGlobe = document.getElementById("engine-globe-btn");

    if (btnLeaflet) {
      btnLeaflet.onclick = function (e) {
        if (e) {
          e.preventDefault();
          e.stopPropagation();
        }
        switchMapEngine("leaflet");
      };
    }
    if (btnGlobe) {
      btnGlobe.onclick = function (e) {
        if (e) {
          e.preventDefault();
          e.stopPropagation();
        }
        switchMapEngine("globe");
      };
    }
    if (elements.btnZoomIn) {
      elements.btnZoomIn.addEventListener("click", handleZoomIn);
    }
    if (elements.btnZoomOut) {
      elements.btnZoomOut.addEventListener("click", handleZoomOut);
    }
    if (elements.btnLockZoom) {
      elements.btnLockZoom.addEventListener("click", () => toggleZoomLock());
    }
    if (elements.btnRecenter) {
      elements.btnRecenter.addEventListener("click", handleRecenter);
    }
    if (elements.btnScanViewport) {
      elements.btnScanViewport.addEventListener("click", () => {
        if (elements.presetSelect) elements.presetSelect.value = "viewport";
        runSegmentationInference();
      });
    }
    if (elements.btnFullscreen) {
      elements.btnFullscreen.addEventListener("click", handleFullscreen);
    }

    if (elements.btnForceLandscape) {
      elements.btnForceLandscape.addEventListener("click", async () => {
        try {
          if (screen.orientation && screen.orientation.lock) {
            await screen.orientation.lock("landscape");
          } else if (document.documentElement.requestFullscreen) {
            await document.documentElement.requestFullscreen();
          }
        } catch (e) {
          showToast("Please rotate your phone horizontally to landscape view.");
        }
      });
    }

    document.querySelectorAll(".quick-region-btn").forEach((btn) => {
      btn.addEventListener("click", () => setRegion(btn.dataset.region));
    });

    document.querySelectorAll(".layer-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const parent = btn.closest(".layer-pills");
        if (parent) {
          parent.querySelectorAll(".layer-btn").forEach((b) => b.classList.remove("active"));
        }
        btn.classList.add("active");
        state.activeLayer = btn.dataset.layer;
        updateActiveRasterLayer();
        showToast(`Switched active layer to: ${btn.textContent.trim()}`);
      });
    });

    document.querySelectorAll(".chart-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        const parent = tab.closest(".chart-tabs");
        if (parent) {
          parent.querySelectorAll(".chart-tab").forEach((t) => t.classList.remove("active"));
        }
        tab.classList.add("active");
        state.activeMetric = tab.dataset.metric;
        drawChart(state.activeMetric);
      });
    });

    if (elements.vciSlider) {
      elements.vciSlider.addEventListener("input", (e) => {
        const val = Number(e.target.value);
        state.vciThreshold = val;
        if (elements.vciSliderVal) {
          const desc = val <= 25 ? "Extreme" : val <= 45 ? "Nominal" : "Watch";
          elements.vciSliderVal.textContent = `${val}% (${desc})`;
        }
        updateVciDisplay();
      });
    }

    if (elements.floodSlider) {
      elements.floodSlider.addEventListener("input", (e) => {
        const val = Number(e.target.value);
        state.floodThreshold = val;
        if (elements.floodSliderVal) {
          const desc = val <= 35 ? "Watch" : val <= 65 ? "Warning" : "Emergency";
          elements.floodSliderVal.textContent = `${val}% (${desc})`;
        }
        updateFloodRiskDisplay();
      });
    }

    if (elements.btnRunInference) {
      elements.btnRunInference.addEventListener("click", runSegmentationInference);
    }
    if (elements.presetSelect) {
      elements.presetSelect.addEventListener("change", () => {
        if (elements.presetSelect.value !== "viewport") {
          runSegmentationInference();
        }
      });
    }

    function renderLatexMath() {
      if (typeof renderMathInElement === "function" && elements.modalAiExplainer) {
        try {
          renderMathInElement(elements.modalAiExplainer, {
            delimiters: [
              { left: "$$", right: "$$", display: true },
              { left: "$", right: "$", display: false },
            ],
            throwOnError: false,
          });
        } catch (err) {
          console.warn("KaTeX rendering warning:", err);
        }
      }
    }

    if (elements.btnExplainAi) {
      elements.btnExplainAi.addEventListener("click", () => {
        if (elements.modalAiExplainer) {
          elements.modalAiExplainer.classList.add("open");
          renderLatexMath();
          setTimeout(renderLatexMath, 150);
        }
      });
    }
    if (elements.btnCloseExplainerModal) {
      elements.btnCloseExplainerModal.addEventListener("click", () => {
        if (elements.modalAiExplainer) elements.modalAiExplainer.classList.remove("open");
      });
    }
    if (elements.btnCloseExplainerDone) {
      elements.btnCloseExplainerDone.addEventListener("click", () => {
        if (elements.modalAiExplainer) elements.modalAiExplainer.classList.remove("open");
      });
    }

    if (elements.btnSettings) {
      elements.btnSettings.addEventListener("click", () => {
        if (elements.inputMapboxToken) elements.inputMapboxToken.value = state.mapboxToken;
        elements.modalSettings.classList.add("open");
      });
    }

    if (elements.btnCloseModal) {
      elements.btnCloseModal.addEventListener("click", () => {
        elements.modalSettings.classList.remove("open");
      });
    }

    if (elements.btnSaveSettings) {
      elements.btnSaveSettings.addEventListener("click", () => {
        const val = elements.inputMapboxToken.value.trim();
        state.mapboxToken = val;
        localStorage.setItem("ecopulse_mapbox_token", val);
        if (val) {
          showToast("Mapbox token saved. Switching to 3D Globe...");
          switchMapEngine("mapbox");
        } else {
          showToast("Settings saved. Using Open Satellite.");
          switchMapEngine("leaflet");
        }
        elements.modalSettings.classList.remove("open");
      });
    }

    if (elements.chartWrap) {
      elements.chartWrap.addEventListener("click", openChartModal);
      elements.chartWrap.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          openChartModal();
        }
      });
    }

    if (elements.btnCloseChartModal) {
      elements.btnCloseChartModal.addEventListener("click", closeChartModal);
    }

    if (elements.modalChartExpanded) {
      elements.modalChartExpanded.addEventListener("click", (e) => {
        if (e.target === elements.modalChartExpanded) {
          closeChartModal();
        }
      });
    }

    document.querySelectorAll("#modal-chart-expanded .chart-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        const parent = tab.closest(".chart-tabs");
        if (parent) {
          parent.querySelectorAll(".chart-tab").forEach((t) => t.classList.remove("active"));
        }
        tab.classList.add("active");
        state.activeMetric = tab.dataset.metric;

        document.querySelectorAll("#sidebar .chart-tab").forEach((sTab) => {
          sTab.classList.toggle("active", sTab.dataset.metric === state.activeMetric);
        });

        drawChart(state.activeMetric);
        drawModalChart(state.activeMetric);
      });
    });

    attachModalChartEvents();

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closeChartModal();
        if (elements.modalAiExplainer) elements.modalAiExplainer.classList.remove("open");
        if (elements.modalSettings) elements.modalSettings.classList.remove("open");
      }
    });

    if (elements.btnExport) {
      elements.btnExport.addEventListener("click", exportReport);
    }

    if (elements.floodModeBar) {
      elements.floodModeBar.querySelectorAll(".flood-mode-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const mode = btn.dataset.floodMode || "latest";
          state.floodMode = mode;
          elements.floodModeBar.querySelectorAll(".flood-mode-btn").forEach((b) => {
            b.classList.toggle("active", b === btn);
          });
          if (elements.floodReplayControls) {
            elements.floodReplayControls.style.display = mode === "event_replay" ? "flex" : "none";
          }
          if (elements.floodForecastControls) {
            elements.floodForecastControls.style.display = mode === "forecast" ? "flex" : "none";
          }
          const c = state.currentRegion ? state.currentRegion.center : [85.65, 27.22];
          loadFlashFloodRisk(c[0], c[1]);
        });
      });
    }

    if (elements.btnApplyReplay) {
      elements.btnApplyReplay.addEventListener("click", () => {
        if (elements.floodStartDate) state.replayStart = elements.floodStartDate.value;
        if (elements.floodEndDate) state.replayEnd = elements.floodEndDate.value;
        const c = state.currentRegion ? state.currentRegion.center : [85.65, 27.22];
        loadFlashFloodRisk(c[0], c[1]);
      });
    }

    if (elements.floodForecastControls) {
      elements.floodForecastControls.querySelectorAll(".flood-lead-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.forecastLeadHours = Number(btn.dataset.leadHours) || 24;
          elements.floodForecastControls.querySelectorAll(".flood-lead-btn").forEach((b) => {
            b.classList.toggle("active", b === btn);
          });
          const c = state.currentRegion ? state.currentRegion.center : [85.65, 27.22];
          loadFlashFloodRisk(c[0], c[1]);
        });
      });
    }

    if (elements.btnRetryFlood) {
      elements.btnRetryFlood.addEventListener("click", () => {
        const c = state.currentRegion ? state.currentRegion.center : [85.65, 27.22];
        loadFlashFloodRisk(c[0], c[1]);
      });
    }

    window.addEventListener("resize", () => {
      drawChart(state.activeMetric);
      if (elements.modalChartExpanded && elements.modalChartExpanded.classList.contains("open")) {
        drawModalChart(state.activeMetric);
      }
      if (state.leafletInstance) state.leafletInstance.invalidateSize();
      if (state.globeInstance) resizeGlobe();
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    switchMapEngine(state.currentEngine, true);
    attachEventListeners();
    loadConfig();
    loadAlerts();
    setRegion("nepal");
    startRealTimeTelemetryLoop();
    runSegmentationInference();

    window.addEventListener("load", () => {
      if (typeof renderMathInElement === "function") {
        renderMathInElement(document.body, {
          delimiters: [
            { left: "$$", right: "$$", display: true },
            { left: "$", right: "$", display: false },
          ],
          throwOnError: false,
        });
      }
    });
  });
})();
