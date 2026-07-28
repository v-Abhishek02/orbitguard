import { useEffect, useRef } from "react";
import * as THREE from "three";

const R_EARTH    = 6371;
const RISK_COLOR = {
  HIGH: "#ef4444",
  MED:  "#f97316",
  LOW:  "#3b82f6",
};

const API_BASE =
  import.meta.env.VITE_API_URL ||
  "http://localhost:8000";

export default function Globe3D({
  objects       = [],
  conjunctions  = [],
  showCones     = true,
  selectedObject= null,
  onSelectObject= () => {},
  filterRisk    = "ALL",
  filterType    = "ALL",
}) {
  const mountRef = useRef(null);
  const sceneRef = useRef({});

  // Rebuild points when data changes
  useEffect(() => {
    if (!sceneRef.current.buildPoints) return;
    let filtered = objects;
    if (filterRisk !== "ALL") {
      filtered = filtered.filter(
        o => o.risk === filterRisk
      );
    }
    if (filterType !== "ALL") {
      filtered = filtered.filter(
        o => o.type === filterType
      );
    }
    sceneRef.current.buildPoints(filtered);
  }, [objects, filterRisk, filterType]);

  // Rebuild conjunction lines when data changes
  useEffect(() => {
    const cg = sceneRef.current.conjGroup;
    if (!cg) return;
    cg.clear();
    conjunctions
      .filter(c => c.risk === "HIGH")
      .slice(0, 60)
      .forEach(c => {
        const g = new THREE.BufferGeometry();
        g.setAttribute(
          "position",
          new THREE.BufferAttribute(
            new Float32Array([
              c.x1,c.y1,c.z1,
              c.x2,c.y2,c.z2
            ]), 3
          )
        );
        cg.add(new THREE.Line(
          g,
          new THREE.LineBasicMaterial({
            color:       "#ef4444",
            transparent: true,
            opacity:     0.55,
          })
        ));
      });
  }, [conjunctions]);

  // Main Three.js setup — runs once
  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return;

    const W = mount.clientWidth  || 800;
    const H = mount.clientHeight || 600;

    // ── Renderer ──────────────────────────────────
    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: "high-performance",
    });
    renderer.setSize(W, H);
    renderer.setPixelRatio(
      Math.min(window.devicePixelRatio, 2)
    );
    renderer.toneMapping =
      THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.0;
    mount.appendChild(renderer.domElement);

    // ── Scene + Camera ─────────────────────────────
    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#000208");

    const camera = new THREE.PerspectiveCamera(
      45, W / H, 50, 500000
    );
    camera.position.set(0, 5000, 22000);
    camera.lookAt(0, 0, 0);

    // ── Orbit Controls ─────────────────────────────
    let drag = false;
    let lastX = 0;
    let lastY = 0;
    let sph   = { theta: 0.4, phi: 1.1, r: 22000 };

    const updateCam = () => {
      camera.position.set(
        sph.r * Math.sin(sph.phi) *
          Math.sin(sph.theta),
        sph.r * Math.cos(sph.phi),
        sph.r * Math.sin(sph.phi) *
          Math.cos(sph.theta)
      );
      camera.lookAt(0, 0, 0);
    };
    updateCam();

    const el = renderer.domElement;

    const onMouseDown = e => {
      drag  = true;
      lastX = e.clientX;
      lastY = e.clientY;
    };
    const onMouseUp = () => { drag = false; };
    const onMouseMove = e => {
      if (!drag) return;
      sph.theta -= (e.clientX - lastX) * 0.004;
      sph.phi    = Math.max(0.05, Math.min(
        Math.PI - 0.05,
        sph.phi - (e.clientY - lastY) * 0.004
      ));
      lastX = e.clientX;
      lastY = e.clientY;
      updateCam();
    };
    const onWheel = e => {
      sph.r = Math.max(
        7000,
        Math.min(80000, sph.r + e.deltaY * 10)
      );
      updateCam();
    };
    const onKeyDown = e => {
      if (e.key === "r" || e.key === "R") {
        sph = { theta: 0.4, phi: 1.1, r: 22000 };
        updateCam();
      }
    };

    el.addEventListener("mousedown", onMouseDown);
    window.addEventListener("mouseup",   onMouseUp);
    window.addEventListener("mousemove", onMouseMove);
    el.addEventListener("wheel",   onWheel);
    window.addEventListener("keydown", onKeyDown);

    // ── Stars ──────────────────────────────────────
    const starGeo = new THREE.BufferGeometry();
    const starPos = new Float32Array(9000);
    for (let i = 0; i < 9000; i += 3) {
      const t = Math.random() * Math.PI * 2;
      const p = Math.acos(2*Math.random()-1);
      const r = 150000 + Math.random() * 50000;
      starPos[i]   = r*Math.sin(p)*Math.cos(t);
      starPos[i+1] = r*Math.sin(p)*Math.sin(t);
      starPos[i+2] = r*Math.cos(p);
    }
    starGeo.setAttribute(
      "position",
      new THREE.BufferAttribute(starPos, 3)
    );
    scene.add(new THREE.Points(
      starGeo,
      new THREE.PointsMaterial({
        color:          "#ffffff",
        size:           80,
        sizeAttenuation:true,
        transparent:    true,
        opacity:        0.85,
      })
    ));

    // ── Earth — load via backend proxy ─────────────
    const loader    = new THREE.TextureLoader();
    let   earthMesh = null;
    let   cloudMesh = null;

    const buildEarthWithTextures = (
      dayTex, nightTex
    ) => {
      // Remove old earth if exists
      if (earthMesh) scene.remove(earthMesh);

      const geo = new THREE.SphereGeometry(
        R_EARTH, 72, 72
      );
      const mat = new THREE.MeshPhongMaterial({
        map:               dayTex,
        emissiveMap:       nightTex || dayTex,
        emissive:          new THREE.Color(
          "#ffffff"
        ),
        emissiveIntensity: nightTex ? 0.5 : 0.0,
        specular:          new THREE.Color(
          "#336699"
        ),
        shininess: 25,
      });
      earthMesh = new THREE.Mesh(geo, mat);
      scene.add(earthMesh);
      console.log("Earth texture loaded");
    };

    const buildProceduralEarth = () => {
      const tc   = document.createElement("canvas");
      tc.width   = 2048;
      tc.height  = 1024;
      const tctx = tc.getContext("2d");

      // Ocean
      const og = tctx.createLinearGradient(
        0, 0, 0, 1024
      );
      og.addColorStop(0,   "#0d3a70");
      og.addColorStop(0.3, "#0e5090");
      og.addColorStop(0.7, "#0e4f90");
      og.addColorStop(1,   "#083060");
      tctx.fillStyle = og;
      tctx.fillRect(0, 0, 2048, 1024);

      // Continents
      tctx.fillStyle = "#2d7a3a";
      const conts = [
        // Americas
        [350, 280, 120, 200, -0.2],
        [380, 500, 90,  180, -0.1],
        // Europe/Africa
        [900, 250, 100, 160, 0.1],
        [950, 430, 90,  260, 0.05],
        // Asia
        [1150, 230, 280, 200, 0.15],
        [1350, 350, 160, 150, 0.1],
        // Australia
        [1420, 580, 120, 90, 0.2],
      ];
      conts.forEach(([x,y,rw,rh,rot]) => {
        tctx.beginPath();
        tctx.ellipse(
          x, y, rw, rh, rot, 0, Math.PI*2
        );
        tctx.fill();
        tctx.strokeStyle = "#1a5c24";
        tctx.lineWidth   = 2;
        tctx.stroke();
      });

      // Ice caps
      tctx.fillStyle = "#e8f4ff";
      tctx.fillRect(0, 0,    2048, 60);
      tctx.fillRect(0, 960,  2048, 64);

      // Grid lines
      tctx.strokeStyle = "rgba(0,180,255,0.06)";
      tctx.lineWidth   = 1;
      for (let x = 0; x < 2048; x += 2048/12) {
        tctx.beginPath();
        tctx.moveTo(x, 0);
        tctx.lineTo(x, 1024);
        tctx.stroke();
      }
      for (let y = 0; y < 1024; y += 1024/6) {
        tctx.beginPath();
        tctx.moveTo(0, y);
        tctx.lineTo(2048, y);
        tctx.stroke();
      }

      const tex = new THREE.CanvasTexture(tc);
      buildEarthWithTextures(tex, null);
    };

    // Build procedural Earth immediately
    // (shows while NASA texture loads)
    buildProceduralEarth();

    // Then load real NASA texture via proxy
    const dayUrl   = `${API_BASE}/proxy/earth-texture`;
    const nightUrl = `${API_BASE}/proxy/earth-night`;

    loader.load(
      dayUrl,
      (dayTex) => {
        loader.load(
          nightUrl,
          (nightTex) => {
            buildEarthWithTextures(dayTex, nightTex);
          },
          undefined,
          () => {
            buildEarthWithTextures(dayTex, null);
          }
        );
      },
      undefined,
      (err) => {
        console.log(
          "NASA texture failed, using procedural"
        );
      }
    );

    // Cloud layer
    const buildClouds = () => {
      const cc   = document.createElement("canvas");
      cc.width   = 1024;
      cc.height  = 512;
      const cctx = cc.getContext("2d");
      cctx.fillStyle = "rgba(0,0,0,0)";
      cctx.fillRect(0, 0, 1024, 512);
      cctx.fillStyle = "rgba(255,255,255,0.22)";
      for (let i = 0; i < 50; i++) {
        cctx.beginPath();
        cctx.ellipse(
          Math.random()*1024,
          Math.random()*512,
          25 + Math.random()*90,
          10 + Math.random()*30,
          Math.random()*Math.PI,
          0, Math.PI*2
        );
        cctx.fill();
      }
      cloudMesh = new THREE.Mesh(
        new THREE.SphereGeometry(
          R_EARTH * 1.006, 64, 64
        ),
        new THREE.MeshPhongMaterial({
          map:         new THREE.CanvasTexture(cc),
          transparent: true,
          opacity:     0.35,
          depthWrite:  false,
        })
      );
      scene.add(cloudMesh);
    };
    buildClouds();

    // Atmosphere glow
    scene.add(new THREE.Mesh(
      new THREE.SphereGeometry(
        R_EARTH * 1.03, 48, 48
      ),
      new THREE.ShaderMaterial({
        vertexShader: `
          varying vec3 vNormal;
          void main(){
            vNormal = normalize(
              normalMatrix * normal
            );
            gl_Position = projectionMatrix
              * modelViewMatrix
              * vec4(position,1.0);
          }
        `,
        fragmentShader: `
          varying vec3 vNormal;
          void main(){
            float i = pow(
              0.65 - dot(
                vNormal, vec3(0.0,0.0,1.0)
              ), 3.5
            );
            gl_FragColor = vec4(
              0.15, 0.45, 1.0, 1.0
            ) * i;
          }
        `,
        side:        THREE.BackSide,
        blending:    THREE.AdditiveBlending,
        transparent: true,
      })
    ));

    // ── Lighting ───────────────────────────────────
    scene.add(new THREE.AmbientLight(
      "#334466", 0.4
    ));
    const sun = new THREE.DirectionalLight(
      "#fffbe8", 2.0
    );
    sun.position.set(35000, 10000, 25000);
    scene.add(sun);
    const fill = new THREE.DirectionalLight(
      "#223355", 0.2
    );
    fill.position.set(-25000, -8000, -15000);
    scene.add(fill);

    // ── Object Points — GPU Shader ─────────────────
    let ptPoints = null;
    let ptGeo    = null;

    const buildPoints = (objs) => {
      if (ptPoints) {
        scene.remove(ptPoints);
        if (ptGeo) ptGeo.dispose();
        ptPoints = null;
        ptGeo    = null;
      }
      if (!objs || objs.length === 0) return;

      const n    = objs.length;
      const pos  = new Float32Array(n * 3);
      const cols = new Float32Array(n * 3);
      const szs  = new Float32Array(n);

      objs.forEach((o, i) => {
        pos[i*3]   = o.x || 0;
        pos[i*3+1] = o.y || 0;
        pos[i*3+2] = o.z || 0;

        const hex = RISK_COLOR[o.risk] || "#3b82f6";
        const col = new THREE.Color(hex);
        cols[i*3]   = col.r;
        cols[i*3+1] = col.g;
        cols[i*3+2] = col.b;

        szs[i] = (
          o.risk === "HIGH" ? 45 :
          o.risk === "MED"  ? 28 : 15
        );
      });

      ptGeo = new THREE.BufferGeometry();
      ptGeo.setAttribute(
        "position",
        new THREE.BufferAttribute(pos, 3)
      );
      ptGeo.setAttribute(
        "color",
        new THREE.BufferAttribute(cols, 3)
      );
      ptGeo.setAttribute(
        "size",
        new THREE.BufferAttribute(szs, 1)
      );

      const mat = new THREE.ShaderMaterial({
        vertexShader: `
          attribute float size;
          attribute vec3  color;
          varying   vec3  vColor;
          void main(){
            vColor = color;
            vec4 mv = modelViewMatrix
              * vec4(position, 1.0);
            gl_PointSize =
              size * (3500.0 / -mv.z);
            gl_Position =
              projectionMatrix * mv;
          }
        `,
        fragmentShader: `
          varying vec3 vColor;
          void main(){
            vec2  uv = gl_PointCoord - 0.5;
            float d  = length(uv);
            if(d > 0.5) discard;
            float a = 1.0 -
              smoothstep(0.25, 0.5, d);
            float g = 1.0 -
              smoothstep(0.0,  0.5, d);
            gl_FragColor = vec4(
              vColor + g * 0.5, a
            );
          }
        `,
        transparent:  true,
        depthWrite:   false,
        vertexColors: true,
        blending:     THREE.AdditiveBlending,
      });

      ptPoints = new THREE.Points(ptGeo, mat);
      ptPoints._objects = objs;
      scene.add(ptPoints);
    };

    sceneRef.current.buildPoints = buildPoints;

    // ── Conjunction Lines Group ────────────────────
    const conjGroup = new THREE.Group();
    scene.add(conjGroup);
    sceneRef.current.conjGroup = conjGroup;

    // ── Raycaster for Click Selection ──────────────
    const raycaster = new THREE.Raycaster();
    raycaster.params.Points.threshold = 200;

    const onClick = e => {
      if (!ptPoints) return;
      const rect  = el.getBoundingClientRect();
      const mouse = new THREE.Vector2(
        ((e.clientX-rect.left)/rect.width)  * 2 - 1,
        -((e.clientY-rect.top)/rect.height) * 2 + 1
      );
      raycaster.setFromCamera(mouse, camera);
      const hits = raycaster.intersectObject(
        ptPoints
      );
      if (hits.length > 0) {
        const obj = ptPoints._objects?.[
          hits[0].index
        ];
        if (obj) onSelectObject(obj);
      } else {
        onSelectObject(null);
      }
    };
    el.addEventListener("click", onClick);

    // ── Hover Tooltip ──────────────────────────────
    let hoverTm = null;
    const onHover = e => {
      clearTimeout(hoverTm);
      hoverTm = setTimeout(() => {
        if (!ptPoints) return;
        const rect  = el.getBoundingClientRect();
        const mouse = new THREE.Vector2(
          ((e.clientX-rect.left)/rect.width)*2-1,
          -((e.clientY-rect.top)/rect.height)*2+1
        );
        raycaster.setFromCamera(mouse, camera);
        const hits = raycaster.intersectObject(
          ptPoints
        );
        const tip = document.getElementById(
          "og-tooltip"
        );
        if (!tip) return;
        if (hits.length > 0) {
          const obj = ptPoints._objects?.[
            hits[0].index
          ];
          if (obj) {
            tip.style.display = "block";
            tip.style.left =
              (e.clientX + 14) + "px";
            tip.style.top  =
              (e.clientY - 8)  + "px";
            tip.innerHTML = `
              <div style="color:#00d4ff;
                font-weight:700;font-size:10px">
                ${obj.name ||
                  "NORAD " + obj.id}
              </div>
              <div style="color:#7ba8c0;
                font-size:9px">
                ${obj.type || "UNKNOWN"} ·
                ${obj.alt || 0}km
              </div>
              <div style="color:#7ba8c0;
                font-size:9px">
                ${obj.lat || 0}° /
                ${obj.lon || 0}°
              </div>
              <div style="color:${
                RISK_COLOR[obj.risk] || "#3b82f6"
              };font-weight:700;font-size:9px">
                ${obj.risk || "LOW"} RISK
              </div>
            `;
          }
        } else {
          tip.style.display = "none";
        }
      }, 60);
    };
    el.addEventListener("mousemove", onHover);

    // ── Animation Loop ─────────────────────────────
    let animId;
    let t = 0;

    const animate = () => {
      animId = requestAnimationFrame(animate);
      t     += 0.016;

      if (earthMesh) {
        earthMesh.rotation.y += 0.000072;
      }
      if (cloudMesh) {
        cloudMesh.rotation.y += 0.000100;
      }

      renderer.render(scene, camera);
    };
    animate();

    // ── Resize Observer ────────────────────────────
    const ro = new ResizeObserver(() => {
      const w = mount.clientWidth;
      const h = mount.clientHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    ro.observe(mount);

    // ── Cleanup ────────────────────────────────────
    return () => {
      cancelAnimationFrame(animId);
      clearTimeout(hoverTm);
      ro.disconnect();
      el.removeEventListener("mousedown", onMouseDown);
      window.removeEventListener("mouseup",   onMouseUp);
      window.removeEventListener("mousemove", onMouseMove);
      el.removeEventListener("wheel",   onWheel);
      window.removeEventListener("keydown", onKeyDown);
      el.removeEventListener("click",  onClick);
      el.removeEventListener("mousemove", onHover);
      renderer.dispose();
      if (mount.contains(renderer.domElement)) {
        mount.removeChild(renderer.domElement);
      }
    };
  }, []); // runs once only

  return (
    <>
      <div
        ref={mountRef}
        style={{
          position: "absolute",
          inset:    0,
          width:    "100%",
          height:   "100%",
        }}
      />
      <div
        id="og-tooltip"
        style={{
          position:       "fixed",
          display:        "none",
          background:     "rgba(2,14,31,0.95)",
          border:         "1px solid #00d4ff66",
          borderRadius:   4,
          padding:        "7px 11px",
          fontFamily:     "'Courier New',monospace",
          pointerEvents:  "none",
          zIndex:         50,
          backdropFilter: "blur(8px)",
          lineHeight:     1.6,
        }}
      />
    </>
  );
}