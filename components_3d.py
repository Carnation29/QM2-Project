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
