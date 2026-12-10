"""Interactive React + Three.js 3D Route & Demand Cityscape component for Streamlit.

Self-contained HTML/JS component using React 18 and Three.js (via esm.sh) so it
works seamlessly inside Streamlit both locally and on Streamlit Community Cloud
without requiring a separate Node.js build server.
"""

from __future__ import annotations

import json
import streamlit.components.v1 as components

from solver import SolveResult
from ui_charts import ROUTE_PALETTE
from vrp_io import VRPInstance


def render_threejs_route_scene(
    instance: VRPInstance,
    result: SolveResult,
    selected_vehicle_id: int | None = None,
    height: int = 620,
) -> None:
    """Render an interactive React + Three.js 3D CVRP route & demand visualization."""
    coords = instance.coords
    min_x, max_x = float(coords[:, 0].min()), float(coords[:, 0].max())
    min_y, max_y = float(coords[:, 1].min()), float(coords[:, 1].max())
    span = max(max_x - min_x, max_y - min_y, 1.0)
    cx = (min_x + max_x) / 2.0
    cy = (min_y + max_y) / 2.0
    scale = 120.0 / span  # Normalize scene to [-60, 60] on X/Z plane

    max_dem = max(int(instance.demands[1:].max()), 1) if instance.dimension > 1 else 1

    def to_3d(x: float, y: float) -> tuple[float, float]:
        return round((x - cx) * scale, 3), round((y - cy) * scale, 3)

    depot_x, depot_z = to_3d(
        float(coords[instance.depot_idx, 0]), float(coords[instance.depot_idx, 1])
    )

    routes_payload = []
    for rm in result.validation.route_metrics:
        v_id = rm.vehicle_id
        color = ROUTE_PALETTE[(v_id - 1) % len(ROUTE_PALETTE)]
        pts = []
        cum_load = 0
        for pos, nid in enumerate(rm.node_sequence):
            idx = instance.id_to_idx[nid]
            px, pz = to_3d(float(coords[idx, 0]), float(coords[idx, 1]))
            dem = int(instance.demands[idx])
            is_depot = nid == instance.depot_id
            if not is_depot:
                cum_load += dem
            pts.append(
                {
                    "id": int(nid),
                    "x": px,
                    "z": pz,
                    "dem": dem,
                    "normDem": round(dem / max_dem, 3),
                    "cumLoad": cum_load if pos < len(rm.node_sequence) - 1 else 0,
                    "stop": pos,
                    "isDepot": is_depot,
                }
            )
        routes_payload.append(
            {
                "vehicleId": v_id,
                "color": color,
                "distance": rm.distance,
                "load": rm.load,
                "capacity": rm.capacity,
                "util": round(rm.utilization_pct, 1),
                "stops": rm.customer_count,
                "points": pts,
            }
        )

    scene_data = {
        "instanceName": result.instance_name,
        "totalDistance": result.total_distance,
        "numVehicles": result.num_vehicles,
        "depot": {"id": int(instance.depot_id), "x": depot_x, "z": depot_z},
        "initialSelectedVehicle": selected_vehicle_id,
        "routes": routes_payload,
    }

    data_json = json.dumps(scene_data)

    html_code = f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif; }}
  html, body, #root {{ width: 100%; height: 100%; overflow: hidden; background: #12131C; border-radius: 18px; }}
  .hud-pill {{
    background: rgba(20, 22, 37, 0.82);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 14px;
    color: #F8FAFC;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
  }}
  .btn {{
    border: 1px solid rgba(255, 255, 255, 0.14);
    background: rgba(255, 255, 255, 0.06);
    color: #CBD5E1;
    padding: 5px 11px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
  }}
  .btn:hover {{ background: rgba(91, 82, 229, 0.35); color: #FFFFFF; border-color: #5B52E5; }}
  .btn.active {{ background: #5B52E5; color: #FFFFFF; border-color: #7C74F2; }}
  select.veh-select {{
    background: rgba(255, 255, 255, 0.08);
    color: #FFFFFF;
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 10px;
    padding: 5px 10px;
    font-size: 12px;
    font-weight: 600;
    outline: none;
    cursor: pointer;
  }}
  select.veh-select option {{ background: #141625; color: #FFFFFF; }}
</style>
</head>
<body>
<div id="root"></div>

<script type="importmap">
{{
  "imports": {{
    "react": "https://esm.sh/react@18.2.0",
    "react-dom/client": "https://esm.sh/react-dom@18.2.0/client",
    "three": "https://esm.sh/three@0.160.0",
    "three/addons/": "https://esm.sh/three@0.160.0/examples/jsm/"
  }}
}}
</script>

<script type="module">
import React, {{ useEffect, useRef, useState }} from "react";
import {{ createRoot }} from "react-dom/client";
import * as THREE from "three";
import {{ OrbitControls }} from "three/addons/controls/OrbitControls.js";

const SCENE_DATA = {data_json};

function Route3DApp() {{
  const mountRef = useRef(null);
  const controlsRef = useRef(null);
  const cameraRef = useRef(null);

  const [selectedVeh, setSelectedVeh] = useState(SCENE_DATA.initialSelectedVehicle || 0);
  const [animateFleet, setAnimateFleet] = useState(true);
  const [autoRotate, setAutoRotate] = useState(false);
  const [camPreset, setCamPreset] = useState("3d");
  const [hoveredNode, setHoveredNode] = useState(null);

  const selectedVehRef = useRef(selectedVeh);
  const animateFleetRef = useRef(animateFleet);
  const autoRotateRef = useRef(autoRotate);

  useEffect(() => {{ selectedVehRef.current = selectedVeh; }}, [selectedVeh]);
  useEffect(() => {{ animateFleetRef.current = animateFleet; }}, [animateFleet]);
  useEffect(() => {{ autoRotateRef.current = autoRotate; }}, [autoRotate]);

  const applyCameraPreset = (preset) => {{
    setCamPreset(preset);
    const cam = cameraRef.current;
    const ctrl = controlsRef.current;
    if (!cam || !ctrl) return;
    if (preset === "top") {{
      cam.position.set(0, 145, 0.01);
      ctrl.target.set(0, 0, 0);
    }} else if (preset === "depot") {{
      cam.position.set(SCENE_DATA.depot.x + 38, 34, SCENE_DATA.depot.z + 38);
      ctrl.target.set(SCENE_DATA.depot.x, 4, SCENE_DATA.depot.z);
    }} else {{
      cam.position.set(82, 78, 92);
      ctrl.target.set(0, 0, 0);
    }}
    ctrl.update();
  }};

  useEffect(() => {{
    const container = mountRef.current;
    if (!container) return;

    const width = container.clientWidth;
    const height = container.clientHeight;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x12131c);
    scene.fog = new THREE.FogExp2(0x12131c, 0.0032);

    const camera = new THREE.PerspectiveCamera(48, width / height, 0.5, 600);
    camera.position.set(82, 78, 92);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({{ antialias: true, powerPreference: "high-performance" }});
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.maxPolarAngle = Math.PI / 2 - 0.04;
    controls.minDistance = 15;
    controls.maxDistance = 260;
    controlsRef.current = controls;

    // Lighting
    scene.add(new THREE.AmbientLight(0xffffff, 0.72));
    const dirLight = new THREE.DirectionalLight(0xa5b4fc, 1.35);
    dirLight.position.set(60, 110, 50);
    scene.add(dirLight);
    const rimLight = new THREE.PointLight(0x5b52e5, 2.0, 220);
    rimLight.position.set(SCENE_DATA.depot.x, 28, SCENE_DATA.depot.z);
    scene.add(rimLight);

    // Subtle 3D Grid Floor
    const grid = new THREE.GridHelper(160, 32, 0x2a2d42, 0x1c1e2e);
    scene.add(grid);

    // Depot Beacon Spire + Halo Ring
    const depotGroup = new THREE.Group();
    depotGroup.position.set(SCENE_DATA.depot.x, 0, SCENE_DATA.depot.z);
    const spireGeo = new THREE.ConeGeometry(2.4, 13, 6);
    const spireMat = new THREE.MeshStandardMaterial({{
      color: 0xa3e635,
      emissive: 0x65a30d,
      emissiveIntensity: 0.7,
      roughness: 0.25,
      metalness: 0.5,
    }});
    const spire = new THREE.Mesh(spireGeo, spireMat);
    spire.position.y = 6.5;
    depotGroup.add(spire);

    const ringGeo = new THREE.RingGeometry(3.4, 4.3, 32);
    const ringMat = new THREE.MeshBasicMaterial({{
      color: 0xa3e635,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.75,
    }});
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.2;
    depotGroup.add(ring);
    scene.add(depotGroup);

    // Build Routes, Customer Demand Pillars, and Fleet Pulse Spheres
    const routeObjects = [];
    const pickableMeshes = [];
    const pillarGeo = new THREE.CylinderGeometry(0.55, 0.72, 1.0, 10);
    const pulseGeo = new THREE.SphereGeometry(0.95, 12, 12);

    SCENE_DATA.routes.forEach((route) => {{
      const col = new THREE.Color(route.color);
      const pts3d = route.points.map((pt, idx) => {{
        const elev = pt.isDepot ? 0.6 : 0.9 + pt.normDem * 3.5;
        return new THREE.Vector3(pt.x, elev, pt.z);
      }});

      // Smooth elevated route curve
      const curve = new THREE.CatmullRomCurve3(pts3d, false, "catmullrom", 0.15);
      const sampled = curve.getPoints(Math.max(40, pts3d.length * 4));
      const lineGeo = new THREE.BufferGeometry().setFromPoints(sampled);
      const lineMat = new THREE.LineBasicMaterial({{
        color: col,
        transparent: true,
        opacity: 0.72,
      }});
      const lineMesh = new THREE.Line(lineGeo, lineMat);
      scene.add(lineMesh);

      // Customer Demand Pillars
      const pillars = [];
      route.points.forEach((pt) => {{
        if (pt.isDepot) return;
        const h = 1.4 + pt.normDem * 7.8;
        const mat = new THREE.MeshStandardMaterial({{
          color: col,
          emissive: col,
          emissiveIntensity: 0.32,
          roughness: 0.35,
          metalness: 0.25,
          transparent: true,
          opacity: 0.95,
        }});
        const mesh = new THREE.Mesh(pillarGeo, mat);
        mesh.scale.set(1, h, 1);
        mesh.position.set(pt.x, h / 2.0, pt.z);
        mesh.userData = {{
          ...pt,
          vehicleId: route.vehicleId,
          routeDistance: route.distance,
          routeLoad: route.load,
          routeCap: route.capacity,
          color: route.color,
        }};
        scene.add(mesh);
        pillars.push(mesh);
        pickableMeshes.push(mesh);
      }});

      // Animated Fleet Pulse Sphere
      const pulseMat = new THREE.MeshBasicMaterial({{
        color: 0xffffff,
        transparent: true,
        opacity: 0.95,
      }});
      const pulseMesh = new THREE.Mesh(pulseGeo, pulseMat);
      scene.add(pulseMesh);

      routeObjects.push({{
        vehicleId: route.vehicleId,
        lineMat,
        pillars,
        pulseMesh,
        pulseMat,
        curve,
        offset: (route.vehicleId * 0.17) % 1.0,
      }});
    }});

    // Raycaster for hover & click
    const raycaster = new THREE.Raycaster();
    const mouse = new THREE.Vector2(-99, -99);

    const onPointerMove = (e) => {{
      const rect = renderer.domElement.getBoundingClientRect();
      mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(mouse, camera);
      const hits = raycaster.intersectObjects(pickableMeshes, false);
      if (hits.length > 0) {{
        setHoveredNode(hits[0].object.userData);
        renderer.domElement.style.cursor = "pointer";
      }} else {{
        setHoveredNode(null);
        renderer.domElement.style.cursor = "grab";
      }}
    }};

    const onClick = () => {{
      raycaster.setFromCamera(mouse, camera);
      const hits = raycaster.intersectObjects(pickableMeshes, false);
      if (hits.length > 0) {{
        const vid = hits[0].object.userData.vehicleId;
        setSelectedVeh((prev) => (prev === vid ? 0 : vid));
      }}
    }};

    renderer.domElement.addEventListener("pointermove", onPointerMove);
    renderer.domElement.addEventListener("click", onClick);

    const onResize = () => {{
      if (!container) return;
      const w = container.clientWidth;
      const h = container.clientHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    }};
    window.addEventListener("resize", onResize);

    // Animation loop
    let animId = 0;
    const clock = new THREE.Clock();
    const animate = () => {{
      animId = requestAnimationFrame(animate);
      const t = clock.getElapsedTime();

      // Depot pulse
      spire.rotation.y = t * 0.8;
      const s = 1.0 + 0.12 * Math.sin(t * 2.5);
      ring.scale.set(s, s, 1);

      const sel = selectedVehRef.current;
      const doAnim = animateFleetRef.current;

      routeObjects.forEach((ro) => {{
        const isFocus = sel === 0 || sel === ro.vehicleId;
        ro.lineMat.opacity = sel === 0 ? 0.68 : isFocus ? 0.98 : 0.10;
        ro.pillars.forEach((p) => {{
          p.material.opacity = sel === 0 ? 0.92 : isFocus ? 1.0 : 0.18;
          p.material.emissiveIntensity = isFocus ? 0.45 : 0.08;
        }});
        ro.pulseMesh.visible = doAnim && isFocus;
        if (doAnim && isFocus) {{
          const u = (t * 0.08 + ro.offset) % 1.0;
          const pos = ro.curve.getPointAt(u);
          ro.pulseMesh.position.copy(pos);
        }}
      }});

      controls.autoRotate = autoRotateRef.current;
      controls.autoRotateSpeed = 0.85;
      controls.update();
      renderer.render(scene, camera);
    }};
    animate();

    return () => {{
      cancelAnimationFrame(animId);
      window.removeEventListener("resize", onResize);
      renderer.domElement.removeEventListener("pointermove", onPointerMove);
      renderer.domElement.removeEventListener("click", onClick);
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {{
        container.removeChild(renderer.domElement);
      }}
    }};
  }}, []);

  const activeRoute = SCENE_DATA.routes.find((r) => r.vehicleId === selectedVeh);

  return React.createElement(
    "div",
    {{ style: {{ position: "relative", width: "100%", height: "100%" }} }},
    React.createElement("div", {{ ref: mountRef, style: {{ width: "100%", height: "100%" }} }}),

    // Top-Left HUD: Title & Camera Controls
    React.createElement(
      "div",
      {{
        className: "hud-pill",
        style: {{
          position: "absolute",
          top: 14,
          left: 14,
          padding: "10px 14px",
          display: "flex",
          flexDirection: "column",
          gap: 8,
        }},
      }},
      React.createElement(
        "div",
        {{ style: {{ display: "flex", alignItems: "center", gap: 10 }} }},
        React.createElement("span", {{
          style: {{
            width: 9,
            height: 9,
            borderRadius: "50%",
            background: "#A3E635",
            boxShadow: "0 0 8px #A3E635",
          }},
        }}),
        React.createElement(
          "span",
          {{ style: {{ fontWeight: 700, fontSize: 13 }} }},
          `${{SCENE_DATA.instanceName}} · 3D Route Topology`
        ),
        React.createElement(
          "span",
          {{ style: {{ fontSize: 11.5, color: "#94A3B8" }} }},
          `Dist ${{SCENE_DATA.totalDistance.toLocaleString()}} · ${{SCENE_DATA.numVehicles}} Vehicles`
        )
      ),
      React.createElement(
        "div",
        {{ style: {{ display: "flex", gap: 6, flexWrap: "wrap" }} }},
        React.createElement(
          "button",
          {{
            className: `btn ${{camPreset === "3d" ? "active" : ""}}`,
            onClick: () => applyCameraPreset("3d"),
          }},
          "3D Cityscape"
        ),
        React.createElement(
          "button",
          {{
            className: `btn ${{camPreset === "top" ? "active" : ""}}`,
            onClick: () => applyCameraPreset("top"),
          }},
          "Top-Down"
        ),
        React.createElement(
          "button",
          {{
            className: `btn ${{camPreset === "depot" ? "active" : ""}}`,
            onClick: () => applyCameraPreset("depot"),
          }},
          "Depot Hub"
        ),
        React.createElement(
          "button",
          {{
            className: `btn ${{animateFleet ? "active" : ""}}`,
            onClick: () => setAnimateFleet((v) => !v),
          }},
          animateFleet ? "● Fleet Live" : "○ Fleet Paused"
        ),
        React.createElement(
          "button",
          {{
            className: `btn ${{autoRotate ? "active" : ""}}`,
            onClick: () => setAutoRotate((v) => !v),
          }},
          "Orbit"
        )
      )
    ),

    // Top-Right HUD: Vehicle Filter
    React.createElement(
      "div",
      {{
        className: "hud-pill",
        style: {{
          position: "absolute",
          top: 14,
          right: 14,
          padding: "8px 12px",
          display: "flex",
          alignItems: "center",
          gap: 8,
        }},
      }},
      React.createElement(
        "span",
        {{ style: {{ fontSize: 11.5, color: "#94A3B8", fontWeight: 600 }} }},
        "Vehicle:"
      ),
      React.createElement(
        "select",
        {{
          className: "veh-select",
          value: selectedVeh,
          onChange: (e) => setSelectedVeh(Number(e.target.value)),
        }},
        React.createElement("option", {{ value: 0 }}, "All Vehicles"),
        SCENE_DATA.routes.map((r) =>
          React.createElement(
            "option",
            {{ key: r.vehicleId, value: r.vehicleId }},
            `VEH-${{String(r.vehicleId).padStart(2, "0")}} · ${{r.stops}} stops · Dist ${{r.distance.toLocaleString()}}`
          )
        )
      )
    ),

    // Bottom-Left HUD: Hover / Selected Vehicle Inspector
    (hoveredNode || activeRoute) &&
      React.createElement(
        "div",
        {{
          className: "hud-pill",
          style: {{
            position: "absolute",
            bottom: 14,
            left: 14,
            padding: "10px 14px",
            minWidth: 250,
          }},
        }},
        hoveredNode
          ? React.createElement(
              "div",
              null,
              React.createElement(
                "div",
                {{ style: {{ fontSize: 12.5, fontWeight: 700, color: hoveredNode.color }} }},
                `Customer #${{hoveredNode.id}} · VEH-${{String(hoveredNode.vehicleId).padStart(2, "0")}} (Stop #${{hoveredNode.stop}})`
              ),
              React.createElement(
                "div",
                {{ style: {{ fontSize: 11.5, color: "#CBD5E1", marginTop: 3 }} }},
                `Demand: ${{hoveredNode.dem}} · Cum. Load: ${{hoveredNode.cumLoad}} / ${{hoveredNode.routeCap}}`
              )
            )
          : React.createElement(
              "div",
              null,
              React.createElement(
                "div",
                {{ style: {{ fontSize: 12.5, fontWeight: 700, color: activeRoute.color }} }},
                `Selected: VEH-${{String(activeRoute.vehicleId).padStart(2, "0")}}`
              ),
              React.createElement(
                "div",
                {{ style: {{ fontSize: 11.5, color: "#CBD5E1", marginTop: 3 }} }},
                `${{activeRoute.stops}} stops · Load ${{activeRoute.load}}/${{activeRoute.capacity}} (${{activeRoute.util}}%) · Dist ${{activeRoute.distance.toLocaleString()}}`
              )
            )
      ),

    // Bottom-Right Hint
    React.createElement(
      "div",
      {{
        style: {{
          position: "absolute",
          bottom: 14,
          right: 16,
          fontSize: 11,
          color: "rgba(203, 213, 225, 0.55)",
          pointerEvents: "none",
        }},
      }},
      "Drag to orbit · Scroll to zoom · Click pillar to isolate vehicle"
    )
  );
}}

createRoot(document.getElementById("root")).render(React.createElement(Route3DApp));
</script>
</body>
</html>
"""
    components.html(html_code, height=height, scrolling=False)


def render_interactive_cat(
    headline_top: str = "small routes,",
    headline_bottom: str = "big savings",
    subtitle: str = "Upload a standard CVRP .vrp file or click Load 60-Node Demo above. Move your cursor to play with the cat — click to pet or toggle nap!",
    height: int = 235,
) -> None:
    """Render an interactive black cat card with cursor-tracking eyes, ear twitch, and purr/nap states."""
    html_code = f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif; }}
  html, body {{ width: 100%; height: 100%; background: transparent; overflow: hidden; }}
  .card {{
    background: #FFFFFF;
    border: 1px solid #EAECF2;
    border-radius: 20px;
    padding: 24px 32px;
    height: 100%;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
    box-shadow: 0 8px 24px rgba(20, 22, 37, 0.04);
    user-select: none;
  }}
  .pill {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    border: 1px solid #E2E8F0;
    background: #F8FAFC;
    color: #475569;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
  }}
  .pill:hover {{ border-color: #5B52E5; color: #5B52E5; background: #EEF2FF; }}
  @keyframes breathe {{
    0%, 100% {{ transform: scaleY(1) translateY(0px); }}
    50% {{ transform: scaleY(1.045) translateY(-2px); }}
  }}
  @keyframes tailWag {{
    0%, 100% {{ transform: rotate(0deg); }}
    50% {{ transform: rotate(9deg); }}
  }}
  @keyframes tailFast {{
    0%, 100% {{ transform: rotate(-4deg); }}
    50% {{ transform: rotate(16deg); }}
  }}
  @keyframes floatUp {{
    0% {{ opacity: 0; transform: translate(0px, 6px) scale(0.7); }}
    25% {{ opacity: 1; }}
    100% {{ opacity: 0; transform: translate(16px, -32px) scale(1.2); }}
  }}
  .breathe {{ transform-origin: center bottom; animation: breathe 2.8s ease-in-out infinite; }}
  .tail {{ transform-origin: 210px 128px; animation: tailWag 3.2s ease-in-out infinite; }}
  .tail.happy {{ animation: tailFast 0.55s ease-in-out infinite; }}
  .float-z {{ animation: floatUp 2.4s ease-out infinite; }}
  .float-z2 {{ animation: floatUp 2.4s ease-out 0.8s infinite; }}
  .float-z3 {{ animation: floatUp 2.4s ease-out 1.6s infinite; }}
  .heart {{ animation: floatUp 1.2s ease-out forwards; }}
</style>
</head>
<body>
<div class="card" id="card">
  <div style="flex: 1 1 300px;">
    <div style="display:flex; align-items:center; gap:10px;">
      <span style="font-size:11px; font-weight:700; letter-spacing:0.08em; color:#64748B; text-transform:uppercase;">
        RoutePulse · Interactive Companion
      </span>
      <button class="pill" id="napBtn">💤 Toggle Nap</button>
    </div>
    <div style="font-size:32px; font-weight:800; color:#141625; line-height:1.1; margin: 10px 0 10px 0;">
      {headline_top}<br/>{headline_bottom}<span style="color:#F472B6;">.</span>
    </div>
    <div id="statusText" style="font-size:13.5px; color:#64748B; max-width:460px; line-height:1.45;">
      {subtitle}
    </div>
  </div>

  <div style="flex: 0 0 auto; cursor: pointer;" id="catWrap" title="Click to pet or double-click to nap!">
    <svg id="catSvg" width="290" height="165" viewBox="0 0 290 165" fill="none" xmlns="http://www.w3.org/2000/svg">
      <ellipse cx="145" cy="148" rx="108" ry="8" fill="#E2E8F0"/>
      <g id="tailGroup" class="tail">
        <path d="M210 132 C238 134, 256 116, 248 96 C243 84, 228 88, 232 101 C235 111, 224 120, 206 120 Z" fill="#181920"/>
      </g>
      <g class="breathe">
        <ellipse cx="158" cy="110" rx="62" ry="34" fill="#14151B"/>
        <ellipse cx="102" cy="106" rx="46" ry="36" fill="#181920"/>
        <!-- Ears -->
        <g id="leftEar" style="transform-origin: 72px 76px; transition: transform 0.15s ease;">
          <path d="M62 88 L55 46 L90 72 Z" fill="#181920" stroke="#181920" stroke-width="5" stroke-linejoin="round"/>
          <path d="M65 84 L61 55 L84 74 Z" fill="#F4A4B8"/>
        </g>
        <g id="rightEar" style="transform-origin: 128px 76px; transition: transform 0.15s ease;">
          <path d="M114 72 L145 46 L140 88 Z" fill="#181920" stroke="#181920" stroke-width="5" stroke-linejoin="round"/>
          <path d="M118 74 L139 55 L135 84 Z" fill="#F4A4B8"/>
        </g>

        <!-- Awake Eyes -->
        <g id="awakeEyes">
          <circle cx="82" cy="106" r="12.5" fill="#FBBF24"/>
          <circle id="pupilL" cx="82" cy="106" r="7.5" fill="#0F172A"/>
          <circle id="glintL" cx="79" cy="103" r="2.3" fill="#FFFFFF"/>

          <circle cx="120" cy="106" r="12.5" fill="#FBBF24"/>
          <circle id="pupilR" cx="120" cy="106" r="7.5" fill="#0F172A"/>
          <circle id="glintR" cx="117" cy="103" r="2.3" fill="#FFFFFF"/>
        </g>

        <!-- Sleeping / Happy Eyes -->
        <g id="sleepEyes" style="display:none;">
          <path d="M72 106 Q82 114 92 106" stroke="#FBBF24" stroke-width="3.4" stroke-linecap="round" fill="none"/>
          <path d="M110 106 Q120 114 130 106" stroke="#FBBF24" stroke-width="3.4" stroke-linecap="round" fill="none"/>
        </g>

        <!-- Blush Cheeks (visible when petted) -->
        <g id="blush" style="opacity:0; transition: opacity 0.25s ease;">
          <ellipse cx="66" cy="118" rx="7" ry="4" fill="#F472B6" opacity="0.55"/>
          <ellipse cx="136" cy="118" rx="7" ry="4" fill="#F472B6" opacity="0.55"/>
        </g>

        <!-- Nose & Whiskers -->
        <ellipse cx="101" cy="116" rx="3.8" ry="2.5" fill="#F472B6"/>
        <path d="M66 114 L44 110 M66 119 L43 121" stroke="#94A3B8" stroke-width="1.2" stroke-linecap="round"/>
        <path d="M136 114 L158 110 M136 119 L159 121" stroke="#94A3B8" stroke-width="1.2" stroke-linecap="round"/>

        <!-- Paws -->
        <ellipse cx="72" cy="138" rx="18" ry="8" fill="#1F2029"/>
        <ellipse cx="132" cy="138" rx="18" ry="8" fill="#1F2029"/>
      </g>

      <!-- Snoring Zzz (when napping) -->
      <g id="snoreGroup" style="display:none;">
        <text class="float-z" x="112" y="90" fill="#5B52E5" font-size="16" font-weight="800">Z</text>
        <text class="float-z2" x="126" y="76" fill="#8B5CF6" font-size="13" font-weight="800">z</text>
        <text class="float-z3" x="138" y="64" fill="#EC4899" font-size="11" font-weight="800">z</text>
      </g>
      <g id="heartsLayer"></g>
    </svg>
  </div>
</div>

<script>
  const card = document.getElementById("card");
  const catSvg = document.getElementById("catSvg");
  const catWrap = document.getElementById("catWrap");
  const napBtn = document.getElementById("napBtn");
  const pupilL = document.getElementById("pupilL");
  const pupilR = document.getElementById("pupilR");
  const glintL = document.getElementById("glintL");
  const glintR = document.getElementById("glintR");
  const awakeEyes = document.getElementById("awakeEyes");
  const sleepEyes = document.getElementById("sleepEyes");
  const snoreGroup = document.getElementById("snoreGroup");
  const tailGroup = document.getElementById("tailGroup");
  const blush = document.getElementById("blush");
  const leftEar = document.getElementById("leftEar");
  const rightEar = document.getElementById("rightEar");
  const heartsLayer = document.getElementById("heartsLayer");
  const statusText = document.getElementById("statusText");

  let isNapping = false;
  let purrTimer = null;

  function setNap(nap) {{
    isNapping = nap;
    awakeEyes.style.display = nap ? "none" : "block";
    sleepEyes.style.display = nap ? "block" : "none";
    snoreGroup.style.display = nap ? "block" : "none";
    napBtn.textContent = nap ? "👀 Wake Up" : "💤 Toggle Nap";
    if (nap) {{
      statusText.textContent = "Shh... napping and snoring peacefully. Click the cat to wake it up!";
    }} else {{
      statusText.textContent = "Move your cursor to play with the cat — click to pet or toggle nap!";
    }}
  }}

  napBtn.addEventListener("click", (e) => {{
    e.stopPropagation();
    setNap(!isNapping);
  }});

  card.addEventListener("mousemove", (e) => {{
    if (isNapping) return;
    const rect = catSvg.getBoundingClientRect();
    const scaleX = 290 / rect.width;
    const scaleY = 165 / rect.height;
    const mx = (e.clientX - rect.left) * scaleX;
    const my = (e.clientY - rect.top) * scaleY;

    const moveEye = (cx, cy, pupil, glint) => {{
      const dx = mx - cx;
      const dy = my - cy;
      const dist = Math.hypot(dx, dy) || 1;
      const maxOff = 4.2;
      const ox = (dx / dist) * Math.min(maxOff, dist * 0.08);
      const oy = (dy / dist) * Math.min(maxOff, dist * 0.08);
      pupil.setAttribute("cx", (cx + ox).toFixed(2));
      pupil.setAttribute("cy", (cy + oy).toFixed(2));
      glint.setAttribute("cx", (cx + ox - 2.6).toFixed(2));
      glint.setAttribute("cy", (cy + oy - 2.6).toFixed(2));
    }};
    moveEye(82, 106, pupilL, glintL);
    moveEye(120, 106, pupilR, glintR);
  }});

  catWrap.addEventListener("mouseenter", () => {{
    leftEar.style.transform = "rotate(-8deg)";
    rightEar.style.transform = "rotate(8deg)";
    setTimeout(() => {{
      leftEar.style.transform = "rotate(0deg)";
      rightEar.style.transform = "rotate(0deg)";
    }}, 180);
  }});

  catWrap.addEventListener("click", () => {{
    if (isNapping) {{
      setNap(false);
      return;
    }}
    // Purr + blush + happy tail + floating heart
    blush.style.opacity = "1";
    tailGroup.classList.add("happy");
    awakeEyes.style.display = "none";
    sleepEyes.style.display = "block";
    statusText.textContent = "purr~ ♪ The cat loves your attention!";

    const heart = document.createElementNS("http://www.w3.org/2000/svg", "text");
    heart.setAttribute("x", String(92 + Math.random() * 26));
    heart.setAttribute("y", "82");
    heart.setAttribute("fill", "#EC4899");
    heart.setAttribute("font-size", "16");
    heart.setAttribute("class", "heart");
    heart.textContent = Math.random() > 0.4 ? "♥" : "♪";
    heartsLayer.appendChild(heart);
    setTimeout(() => heart.remove(), 1250);

    clearTimeout(purrTimer);
    purrTimer = setTimeout(() => {{
      if (!isNapping) {{
        blush.style.opacity = "0";
        tailGroup.classList.remove("happy");
        awakeEyes.style.display = "block";
        sleepEyes.style.display = "none";
        statusText.textContent = "Move your cursor to play with the cat — click to pet or toggle nap!";
      }}
    }}, 1100);
  }});
</script>
</body>
</html>
"""
    components.html(html_code, height=height, scrolling=False)
