# Included in LiveViewerCaseBuilder.jl

# ------------------------------------------------------------------------------
# 6. Starter Case Templates (7 ready-to-edit presets)
# ------------------------------------------------------------------------------
function _base_gpu_cfg(; double_pos = false, tic = false, r_sub = 1, rx_sub = 4, grid_cells = false)
    return Dict{String, Any}(
        "cellSubdivision" => r_sub,
        "dualGPU" => false,
        "xCellSubdivision" => rx_sub,
        "useGraph" => true,
        "doublePosition" => double_pos,
        "originShift" => true,
        "tensileInstabilityControl" => tic,
        "exportSingleVTKHDF" => true,
        "exportGridCells" => grid_cells,
        "outputVariables" => ["Velocity", "Pressure", "Density", "Type", "GroupMarker"],
    )
end

function _base_constants(; rho0 = 1000.0, g = 9.81, c0 = 35.0, gamma = 7.0,
                           cfl = 0.2, delta_phi = 0.1, p_bg = 0.0)
    return Dict{String, Any}(
        "rho0" => rho0,
        "g" => g,
        "c0" => c0,
        "gamma" => gamma,
        "CFL" => cfl,
        "deltaPhi" => delta_phi,
        "backgroundPressure" => p_bg,
    )
end

"""
    builder_templates() -> Vector{Dict{String, Any}}

Return starter case presets for the GUI Case Builder.
"""
function builder_templates()
    templates = Dict{String, Any}[
        # 1. 2D Dam Break (mDBC)
        Dict{String, Any}(
            "id" => "dam_break_2d",
            "title" => "2D Dam Break (mDBC)",
            "description" => "Classic 2D dam break in an open tank with hydrostatic water column, SimpleMDBC walls, and impact/wave probes.",
            "spec" => Dict{String, Any}(
                "simulationName" => "DamBreak2D",
                "dimensions" => 2,
                "floatType" => "Float32",
                "dx" => 0.02,
                "simulationTime" => 1.6,
                "outputTimes" => 0.01,
                "saveLocation" => "",
                "constants" => _base_constants(; c0 = 35.0, cfl = 0.2),
                "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.3, "h" => nothing),
                "boundaryMode" => "SimpleMDBC",
                "viscosity" => Dict{String, Any}("type" => "ArtificialViscosity", "alpha" => 0.02, "boundaryFactor" => 1.0, "nu0" => 1e-6, "smagorinsky" => 0.12, "blin" => 0.0066),
                "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
                "shiftingMode" => "NoShifting",
                "timeStepping" => "SymplecticTimeStepping",
                "gpu" => _base_gpu_cfg(),
                "shapes" => Any[
                    Dict{String, Any}(
                        "id" => "tank", "name" => "Tank", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "polyline",
                        "points" => Any[[0.0, 1.0], [0.0, 0.0], [1.6, 0.0], [1.6, 1.0]],
                        "thickness" => 0.06, "side" => "right", "closed" => false,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "water", "name" => "WaterColumn", "type" => "Fluid", "groupMarker" => 2,
                        "kind" => "rectangle", "x" => 0.0, "y" => 0.0, "width" => 0.6, "height" => 0.3,
                        "angle" => 0.0, "centered" => false,
                        "sampling" => "lattice", "includeSurface" => false, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => true, "waterLevel" => nothing,
                    ),
                ],
                "probes" => Any[
                    Dict{String, Any}("id" => "p1", "name" => "P1_Wall", "probeType" => "pressure", "x" => 1.56, "y" => 0.06, "z" => 0.0, "radius" => nothing),
                    Dict{String, Any}("id" => "h1", "name" => "H1_Mid", "probeType" => "water_column", "x" => 0.9, "y" => 0.0, "z" => 0.0, "radius" => nothing),
                    Dict{String, Any}("id" => "h2", "name" => "H2_Far", "probeType" => "water_column", "x" => 1.3, "y" => 0.0, "z" => 0.0, "radius" => nothing),
                ],
            ),
        ),

        # 2. 2D Still Wedge Tank
        Dict{String, Any}(
            "id" => "still_wedge_2d",
            "title" => "2D Still Wedge Tank",
            "description" => "Hydrostatic still tank with a central 45° triangular wedge obstacle, UpdatedMDBC, and pressure sensors.",
            "spec" => Dict{String, Any}(
                "simulationName" => "StillWedge2D",
                "dimensions" => 2,
                "floatType" => "Float32",
                "dx" => 0.02,
                "simulationTime" => 2.0,
                "outputTimes" => 0.02,
                "saveLocation" => "",
                "constants" => _base_constants(; c0 = 42.5, cfl = 0.2),
                "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.2, "h" => nothing),
                "boundaryMode" => "UpdatedMDBC",
                "viscosity" => Dict{String, Any}("type" => "ArtificialViscosity", "alpha" => 0.01, "boundaryFactor" => 1.0, "nu0" => 1e-6, "smagorinsky" => 0.12, "blin" => 0.0066),
                "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
                "shiftingMode" => "NoShifting",
                "timeStepping" => "SymplecticTimeStepping",
                "gpu" => _base_gpu_cfg(),
                "shapes" => Any[
                    Dict{String, Any}(
                        "id" => "tank", "name" => "Tank", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "polyline",
                        "points" => Any[[0.0, 0.7], [0.0, 0.0], [2.2, 0.0], [2.2, 0.7]],
                        "thickness" => 0.06, "side" => "right", "closed" => false,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "wedge", "name" => "Wedge", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "polygon",
                        "vertices" => Any[[0.84, 0.0], [1.36, 0.0], [1.10, 0.26]],
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "water", "name" => "Water", "type" => "Fluid", "groupMarker" => 2,
                        "kind" => "rectangle", "x" => 0.0, "y" => 0.0, "width" => 2.2, "height" => 0.5,
                        "angle" => 0.0, "centered" => false,
                        "sampling" => "lattice", "includeSurface" => false, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => true, "waterLevel" => nothing,
                    ),
                ],
                "probes" => Any[
                    Dict{String, Any}("id" => "p_floor", "name" => "P_Floor", "probeType" => "pressure", "x" => 0.45, "y" => 0.04, "z" => 0.0, "radius" => nothing),
                    Dict{String, Any}("id" => "p_wedge", "name" => "P_Apex", "probeType" => "pressure", "x" => 1.10, "y" => 0.30, "z" => 0.0, "radius" => nothing),
                ],
            ),
        ),

        # 3. 2D Sloped Beach Wave Flume
        Dict{String, Any}(
            "id" => "wave_tank_2d",
            "title" => "2D Sloped Beach Wave Flume",
            "description" => "Wave flume with a moving piston wavemaker, 1:4 sloping beach, and three wave elevation gauges.",
            "spec" => Dict{String, Any}(
                "simulationName" => "WaveTank2D",
                "dimensions" => 2,
                "floatType" => "Float32",
                "dx" => 0.02,
                "simulationTime" => 4.0,
                "outputTimes" => 0.02,
                "saveLocation" => "",
                "constants" => _base_constants(; c0 = 30.0, cfl = 0.2),
                "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.2, "h" => nothing),
                "boundaryMode" => "NoMDBC",
                "viscosity" => Dict{String, Any}("type" => "ArtificialViscosity", "alpha" => 0.02, "boundaryFactor" => 0.0, "nu0" => 1e-6, "smagorinsky" => 0.12, "blin" => 0.0066),
                "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
                "shiftingMode" => "NoShifting",
                "timeStepping" => "SymplecticTimeStepping",
                "gpu" => _base_gpu_cfg(),
                "shapes" => Any[
                    Dict{String, Any}(
                        "id" => "flume", "name" => "FlumeBeach", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "polyline",
                        "points" => Any[[0.0, 0.9], [0.0, 0.0], [3.0, 0.0], [5.0, 0.55], [5.0, 0.9]],
                        "thickness" => 0.06, "side" => "right", "closed" => false,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "piston", "name" => "Piston", "type" => "Moving", "groupMarker" => 3,
                        "kind" => "rectangle", "x" => 0.14, "y" => 0.02, "width" => 0.06, "height" => 0.80,
                        "angle" => 0.0, "centered" => false,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => false, "waterLevel" => nothing,
                        "motion" => Dict{String, Any}(
                            "velocity" => 0.45, "startTime" => 0.2, "duration" => 1.2,
                            "dirX" => 1.0, "dirY" => 0.0, "dirZ" => 0.0, "moveParticles" => true,
                        ),
                    ),
                    Dict{String, Any}(
                        "id" => "water", "name" => "Water", "type" => "Fluid", "groupMarker" => 2,
                        "kind" => "polygon",
                        "vertices" => Any[[0.20, 0.0], [3.0, 0.0], [4.45, 0.40], [0.20, 0.40]],
                        "sampling" => "lattice", "includeSurface" => false, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => true, "waterLevel" => nothing,
                    ),
                ],
                "probes" => Any[
                    Dict{String, Any}("id" => "wg1", "name" => "WG1", "probeType" => "water_column", "x" => 1.2, "y" => 0.0, "z" => 0.0, "radius" => nothing),
                    Dict{String, Any}("id" => "wg2", "name" => "WG2", "probeType" => "water_column", "x" => 2.4, "y" => 0.0, "z" => 0.0, "radius" => nothing),
                    Dict{String, Any}("id" => "wg3", "name" => "WG3", "probeType" => "water_column", "x" => 3.6, "y" => 0.16, "z" => 0.0, "radius" => nothing),
                ],
            ),
        ),

        # 4. 2D Floating Cylinder (conforming)
        Dict{String, Any}(
            "id" => "floating_cylinder_2d",
            "title" => "2D Floating Cylinder",
            "description" => "Conforming-sampled buoyant cylinder half-submerged in a 2D tank with LaminarSPS viscosity.",
            "spec" => Dict{String, Any}(
                "simulationName" => "FloatingCylinder2D",
                "dimensions" => 2,
                "floatType" => "Float32",
                "dx" => 0.025,
                "simulationTime" => 4.0,
                "outputTimes" => 0.02,
                "saveLocation" => "",
                "constants" => _base_constants(; c0 = 35.0, cfl = 0.2),
                "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.2, "h" => nothing),
                "boundaryMode" => "NoMDBC",
                "viscosity" => Dict{String, Any}("type" => "LaminarSPS", "alpha" => 0.01, "boundaryFactor" => 1.0, "nu0" => 1e-6, "smagorinsky" => 0.12, "blin" => 0.0066),
                "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
                "shiftingMode" => "NoShifting",
                "timeStepping" => "SingleNeighborTimeStepping",
                "gpu" => _base_gpu_cfg(),
                "shapes" => Any[
                    Dict{String, Any}(
                        "id" => "cyl", "name" => "Cylinder", "type" => "Floating", "groupMarker" => 3,
                        "kind" => "circle", "cx" => 1.5, "cy" => 1.2, "radius" => 0.25, "n" => 64,
                        "sampling" => "conforming", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => false, "waterLevel" => nothing,
                        "floating" => Dict{String, Any}("relativeWeight" => 0.65, "pauseTime" => 0.3),
                    ),
                    Dict{String, Any}(
                        "id" => "tank", "name" => "Tank", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "polyline",
                        "points" => Any[[0.0, 1.8], [0.0, 0.0], [3.0, 0.0], [3.0, 1.8]],
                        "thickness" => 0.075, "side" => "right", "closed" => false,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "water", "name" => "Water", "type" => "Fluid", "groupMarker" => 2,
                        "kind" => "rectangle", "x" => 0.0, "y" => 0.0, "width" => 3.0, "height" => 1.2,
                        "angle" => 0.0, "centered" => false,
                        "sampling" => "lattice", "includeSurface" => false, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => true, "waterLevel" => nothing,
                    ),
                ],
                "probes" => Any[
                    Dict{String, Any}("id" => "wg_l", "name" => "WG_Left", "probeType" => "water_column", "x" => 0.6, "y" => 0.0, "z" => 0.0, "radius" => nothing),
                    Dict{String, Any}("id" => "wg_r", "name" => "WG_Right", "probeType" => "water_column", "x" => 2.4, "y" => 0.0, "z" => 0.0, "radius" => nothing),
                ],
            ),
        ),

        # 5. 2D Lid-Driven Cavity
        Dict{String, Any}(
            "id" => "lid_driven_cavity_2d",
            "title" => "2D Lid-Driven Cavity (Re=100)",
            "description" => "Zero-gravity Re=100 cavity with velocity-only moving lid, SimpleMDBC, ConsistentShifting, RK4, and centerline velocity probes.",
            "spec" => Dict{String, Any}(
                "simulationName" => "LidDrivenCavity2D",
                "dimensions" => 2,
                "floatType" => "Float32",
                "dx" => 0.02,
                "simulationTime" => 10.0,
                "outputTimes" => 0.05,
                "saveLocation" => "",
                "constants" => _base_constants(; rho0 = 1000.0, g = 0.0, c0 = 10.0, cfl = 0.2),
                "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.3, "h" => nothing),
                "boundaryMode" => "SimpleMDBC",
                "viscosity" => Dict{String, Any}("type" => "Laminar", "alpha" => 0.01, "boundaryFactor" => 1.0, "nu0" => 0.01, "smagorinsky" => 0.12, "blin" => 0.0066),
                "densityDiffusion" => Dict{String, Any}("type" => "ZeroGravityLinearDensityDiffusion"),
                "shiftingMode" => "ConsistentShifting",
                "timeStepping" => "RK4TimeStepping",
                "gpu" => _base_gpu_cfg(; double_pos = true, tic = true),
                "shapes" => Any[
                    Dict{String, Any}(
                        "id" => "walls", "name" => "Walls", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "polyline",
                        "points" => Any[[0.0, 1.0], [0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
                        "thickness" => 0.06, "side" => "right", "closed" => false,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "lid", "name" => "MovingLid", "type" => "Moving", "groupMarker" => 2,
                        "kind" => "polyline",
                        "points" => Any[[-0.06, 1.0], [1.06, 1.0]],
                        "thickness" => 0.06, "side" => "left", "closed" => false,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => false, "waterLevel" => nothing,
                        "motion" => Dict{String, Any}(
                            "velocity" => 1.0, "startTime" => 0.0, "duration" => 10.0,
                            "dirX" => 1.0, "dirY" => 0.0, "dirZ" => 0.0, "moveParticles" => false,
                        ),
                    ),
                    Dict{String, Any}(
                        "id" => "fluid", "name" => "CavityFluid", "type" => "Fluid", "groupMarker" => 3,
                        "kind" => "rectangle", "x" => 0.0, "y" => 0.0, "width" => 1.0, "height" => 1.0,
                        "angle" => 0.0, "centered" => false,
                        "sampling" => "lattice", "includeSurface" => false, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                ],
                "probes" => Any[
                    Dict{String, Any}("id" => "u_top", "name" => "U_Top", "probeType" => "velocity", "x" => 0.5, "y" => 0.85, "z" => 0.0, "radius" => nothing),
                    Dict{String, Any}("id" => "u_mid", "name" => "U_Center", "probeType" => "velocity", "x" => 0.5, "y" => 0.5, "z" => 0.0, "radius" => nothing),
                    Dict{String, Any}("id" => "u_bot", "name" => "U_Bottom", "probeType" => "velocity", "x" => 0.5, "y" => 0.15, "z" => 0.0, "radius" => nothing),
                ],
            ),
        ),

        # 6. 3D Dam Break with Box Obstacle
        Dict{String, Any}(
            "id" => "dam_break_3d",
            "title" => "3D Dam Break with Obstacle",
            "description" => "3D prism-extruded dam break impacting a box obstacle (MARIN-inspired), UpdatedMDBC, and impact/height probes.",
            "spec" => Dict{String, Any}(
                "simulationName" => "DamBreak3DObstacle",
                "dimensions" => 3,
                "floatType" => "Float32",
                "dx" => 0.04,
                "simulationTime" => 2.0,
                "outputTimes" => 0.02,
                "saveLocation" => "",
                "constants" => _base_constants(; c0 = 35.0, cfl = 0.2),
                "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.3, "h" => nothing),
                "boundaryMode" => "UpdatedMDBC",
                "viscosity" => Dict{String, Any}("type" => "ArtificialViscosity", "alpha" => 0.01, "boundaryFactor" => 0.0, "nu0" => 1e-6, "smagorinsky" => 0.12, "blin" => 0.0066),
                "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
                "shiftingMode" => "NoShifting",
                "timeStepping" => "SymplecticTimeStepping",
                "gpu" => _base_gpu_cfg(; r_sub = 1, rx_sub = 4),
                "shapes" => Any[
                    Dict{String, Any}(
                        "id" => "walls", "name" => "TankWalls", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "polyline",
                        "points" => Any[[0.0, 0.0], [1.6, 0.0], [1.6, 0.6], [0.0, 0.6]],
                        "thickness" => 0.08, "side" => "outward", "closed" => true,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => -0.08, "zMax" => 0.60, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "floor", "name" => "TankFloor", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "rectangle", "x" => -0.08, "y" => -0.08, "width" => 1.76, "height" => 0.76,
                        "angle" => 0.0, "centered" => false,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => -0.08, "zMax" => 0.0, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "obstacle", "name" => "BoxObstacle", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "rectangle", "x" => 1.08, "y" => 0.18, "width" => 0.16, "height" => 0.24,
                        "angle" => 0.0, "centered" => false,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.16, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "water", "name" => "WaterBlock", "type" => "Fluid", "groupMarker" => 2,
                        "kind" => "rectangle", "x" => 0.0, "y" => 0.0, "width" => 0.60, "height" => 0.60,
                        "angle" => 0.0, "centered" => false,
                        "sampling" => "lattice", "includeSurface" => false, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.36, "hydrostatic" => true, "waterLevel" => nothing,
                    ),
                ],
                "probes" => Any[
                    Dict{String, Any}("id" => "p1", "name" => "P1_Impact", "probeType" => "pressure", "x" => 1.04, "y" => 0.30, "z" => 0.04, "radius" => nothing),
                    Dict{String, Any}("id" => "h1", "name" => "H1_Channel", "probeType" => "water_column", "x" => 0.90, "y" => 0.30, "z" => 0.0, "radius" => nothing),
                    Dict{String, Any}("id" => "h2", "name" => "H2_Reservoir", "probeType" => "water_column", "x" => 0.30, "y" => 0.30, "z" => 0.0, "radius" => nothing),
                ],
            ),
        ),

        # 7. Blank 2D Canvas
        Dict{String, Any}(
            "id" => "blank_2d",
            "title" => "Blank 2D Canvas (4m × 3m)",
            "description" => "Clean empty 4 m × 3 m coordinate grid ready to draw custom SPH geometry from scratch.",
            "spec" => Dict{String, Any}(
                "simulationName" => "CustomCase2D",
                "dimensions" => 2,
                "floatType" => "Float32",
                "dx" => 0.02,
                "simulationTime" => 2.0,
                "outputTimes" => 0.02,
                "saveLocation" => "",
                "constants" => _base_constants(; c0 = 35.0, cfl = 0.2),
                "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.3, "h" => nothing),
                "boundaryMode" => "NoMDBC",
                "viscosity" => Dict{String, Any}("type" => "ArtificialViscosity", "alpha" => 0.02, "boundaryFactor" => 1.0, "nu0" => 1e-6, "smagorinsky" => 0.12, "blin" => 0.0066),
                "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
                "shiftingMode" => "NoShifting",
                "timeStepping" => "SymplecticTimeStepping",
                "gpu" => _base_gpu_cfg(),
                "shapes" => Any[],
                "probes" => Any[],
            ),
        ),

        # 8. 3D Still Tank (Open Box)
        Dict{String, Any}(
            "id" => "still_tank_3d",
            "title" => "3D Still Tank (Open Box)",
            "description" => "3D open rectangular tank with floor, walls, hydrostatic water box, and a floor pressure sensor.",
            "spec" => Dict{String, Any}(
                "simulationName" => "StillTank3D",
                "dimensions" => 3,
                "floatType" => "Float32",
                "dx" => 0.04,
                "simulationTime" => 1.5,
                "outputTimes" => 0.02,
                "saveLocation" => "",
                "constants" => _base_constants(; c0 = 25.0, cfl = 0.2),
                "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.2, "h" => nothing),
                "boundaryMode" => "NoMDBC",
                "viscosity" => Dict{String, Any}("type" => "ArtificialViscosity", "alpha" => 0.02, "boundaryFactor" => 1.0, "nu0" => 1e-6, "smagorinsky" => 0.12, "blin" => 0.0066),
                "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
                "shiftingMode" => "NoShifting",
                "timeStepping" => "SymplecticTimeStepping",
                "gpu" => _base_gpu_cfg(),
                "shapes" => Any[
                    Dict{String, Any}(
                        "id" => "floor3d", "name" => "TankFloor", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "rectangle", "x" => -0.08, "y" => -0.08, "width" => 1.36, "height" => 0.96,
                        "angle" => 0.0, "centered" => false,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => -0.08, "zMax" => 0.0, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "walls3d", "name" => "TankWalls", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "polyline",
                        "points" => Any[[0.0, 0.0], [1.2, 0.0], [1.2, 0.8], [0.0, 0.8]],
                        "thickness" => 0.08, "side" => "outward", "closed" => true,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.6, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "water3d", "name" => "WaterBox", "type" => "Fluid", "groupMarker" => 2,
                        "kind" => "rectangle", "x" => 0.0, "y" => 0.0, "width" => 1.2, "height" => 0.8,
                        "angle" => 0.0, "centered" => false,
                        "sampling" => "lattice", "includeSurface" => false, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.36, "hydrostatic" => true, "waterLevel" => nothing,
                    ),
                ],
                "probes" => Any[
                    Dict{String, Any}("id" => "p3d_floor", "name" => "P_Floor", "probeType" => "pressure", "x" => 0.6, "y" => 0.4, "z" => 0.04, "radius" => nothing),
                ],
            ),
        ),

        # 9. 3D Dam Break with STL Boat Hull
        Dict{String, Any}(
            "id" => "stl_hull_3d",
            "title" => "3D Dam Break with STL Boat Hull",
            "description" => "3D dam break impacting a pre-loaded *.STL boat hull (principal_hull.stl) discretized directly into particles.",
            "spec" => Dict{String, Any}(
                "simulationName" => "STLHullDamBreak3D",
                "dimensions" => 3,
                "floatType" => "Float32",
                "dx" => 0.03,
                "simulationTime" => 2.0,
                "outputTimes" => 0.02,
                "saveLocation" => "",
                "constants" => _base_constants(; c0 = 30.0, cfl = 0.2),
                "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.2, "h" => nothing),
                "boundaryMode" => "NoMDBC",
                "viscosity" => Dict{String, Any}("type" => "ArtificialViscosity", "alpha" => 0.02, "boundaryFactor" => 1.0, "nu0" => 1e-6, "smagorinsky" => 0.12, "blin" => 0.0066),
                "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
                "shiftingMode" => "NoShifting",
                "timeStepping" => "SymplecticTimeStepping",
                "gpu" => _base_gpu_cfg(),
                "shapes" => Any[
                    Dict{String, Any}(
                        "id" => "floor_stl3d", "name" => "TankFloor", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "rectangle", "x" => -0.06, "y" => -0.06, "width" => 2.32, "height" => 0.92,
                        "angle" => 0.0, "centered" => false,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => -0.06, "zMax" => 0.0, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "walls_stl3d", "name" => "TankWalls", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "polyline",
                        "points" => Any[[0.0, 0.0], [2.2, 0.0], [2.2, 0.8], [0.0, 0.8]],
                        "thickness" => 0.06, "side" => "outward", "closed" => true,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.7, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "hull_stl3d", "name" => "BoatHullSTL", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "stl",
                        "path" => normpath(joinpath(@__DIR__, "..", "example", "data", "current_hull", "principal_hull.stl")),
                        "scale" => 1.0,
                        "tx" => 1.35, "ty" => 0.40, "tz" => 0.08,
                        "rx" => 0.0, "ry" => 0.0, "rz" => 0.0,
                        "checkClosed" => true,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "layers" => nothing, "iterations" => 30,
                        "triangleCount" => 2478,
                        "stlBounds" => Dict{String, Any}(
                            "min" => Any[-0.509424, -0.127808, 0.022770],
                            "max" => Any[0.540039, 0.127808, 0.173844],
                        ),
                        "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "water_stl3d", "name" => "WaterColumn", "type" => "Fluid", "groupMarker" => 2,
                        "kind" => "rectangle", "x" => 0.0, "y" => 0.0, "width" => 0.65, "height" => 0.8,
                        "angle" => 0.0, "centered" => false,
                        "sampling" => "lattice", "includeSurface" => false, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.45, "hydrostatic" => true, "waterLevel" => nothing,
                    ),
                ],
                "probes" => Any[
                    Dict{String, Any}("id" => "p_bow", "name" => "P_Bow", "probeType" => "pressure", "x" => 0.82, "y" => 0.40, "z" => 0.14, "radius" => nothing),
                    Dict{String, Any}("id" => "h_mid", "name" => "H_Mid", "probeType" => "water_column", "x" => 0.75, "y" => 0.40, "z" => 0.0, "radius" => nothing),
                ],
            ),
        ),

        # 10. Blank 3D Canvas
        Dict{String, Any}(
            "id" => "blank_3d",
            "title" => "Blank 3D Canvas (2m × 1m × 0.8m)",
            "description" => "Clean empty 3D workspace ready to build custom 3D SPH cases with Plan/Front/Side/3D views and Quick 3D Builders.",
            "spec" => Dict{String, Any}(
                "simulationName" => "CustomCase3D",
                "dimensions" => 3,
                "floatType" => "Float32",
                "dx" => 0.04,
                "simulationTime" => 2.0,
                "outputTimes" => 0.02,
                "saveLocation" => "",
                "constants" => _base_constants(; c0 = 30.0, cfl = 0.2),
                "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.2, "h" => nothing),
                "boundaryMode" => "NoMDBC",
                "viscosity" => Dict{String, Any}("type" => "ArtificialViscosity", "alpha" => 0.02, "boundaryFactor" => 1.0, "nu0" => 1e-6, "smagorinsky" => 0.12, "blin" => 0.0066),
                "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
                "shiftingMode" => "NoShifting",
                "timeStepping" => "SymplecticTimeStepping",
                "gpu" => _base_gpu_cfg(),
                "shapes" => Any[],
                "probes" => Any[],
            ),
        ),
    ]
    for jet in (false, true)
        spec = deepcopy(first(templates)["spec"])
        spec["simulationName"] = jet ? "InletJet2D" : "InletChannel2D"
        spec["boundaryMode"] = jet ? "SimpleMDBC" : "NoMDBC"
        spec["simulationTime"] = 0.5
        spec["probes"] = Any[]
        wall, water = spec["shapes"]
        merge!(wall, Dict("name" => "Floor", "groupMarker" => 10,
            "points" => [[-0.16, 0.0], [1.16, 0.0]], "thickness" => 0.08))
        merge!(water, Dict("name" => "Initial fluid", "groupMarker" => 1,
            "x" => jet ? 0.42 : 0.02, "y" => jet ? 0.3 : 0.02,
            "width" => jet ? 0.16 : 0.96, "height" => 0.18,
            "includeSurface" => true, "hydrostatic" => !jet, "waterLevel" => nothing))
        spec["inlet"] = Dict{String,Any}("mode" => jet ? "jet" : "channel",
            "left" => 0.0, "right" => 1.0, "velocity" => 0.5, "inletLayers" => 6,
            "outletLayers" => 8, "level" => 0.2, "firstHeight" => 0.02, "hydrostatic" => true,
            "nozzleMin" => 0.42, "nozzleMax" => 0.58, "height" => 0.5, "outletHeight" => 0.16)
        push!(templates, Dict("id" => jet ? "inlet_jet_2d" : "inlet_channel_2d",
            "title" => jet ? "2D Inlet · Downward jet" : "2D Inlet · Open channel",
            "description" => "Prescribed inlet velocity with generated outlet buffers.", "spec" => spec))
    end
    spray = deepcopy(only(t["spec"] for t in templates if t["id"] == "dam_break_3d"))
    spray["simulationName"] = "SpinningSpray3D"
    spray["boundaryMode"] = "NoMDBC"
    spray["simulationTime"] = 0.6
    spray["probes"] = Any[]
    filter!(s -> s["id"] in ("walls", "floor", "water"), spray["shapes"])
    water = only(s for s in spray["shapes"] if s["id"] == "water")
    merge!(water, Dict("name" => "Shallow pool", "width" => 1.6, "zMax" => 0.12))
    spray["inlet"] = Dict{String,Any}("mode" => "spinning", "hubX" => 0.8, "hubY" => 0.3,
        "hubZ" => 0.32, "armRadius" => 0.12, "rpm" => 60.0, "diameter" => 0.08,
        "velocity" => 1.5, "nozzles" => 2, "elevation" => 45.0, "phase" => 0.0)
    push!(templates, Dict("id" => "spinning_spray_3d", "title" => "3D Inlet · Spinning spray",
        "description" => "Two rotating nozzles above a shallow pool.", "spec" => spray))
    refined = deepcopy(only(t["spec"] for t in templates if t["id"] == "dam_break_2d"))
    refined["simulationName"] = "RefinedDamBreak2D"
    empty!(refined["probes"])
    refined["boundaryMode"] = "NoMDBC"
    refined["refinement"] = Any[Dict("lower"=>[0.15,0.05], "upper"=>[0.52,0.45], "ratio"=>2)]
    push!(templates, Dict("id"=>"refined_dam_break_2d", "title"=>"2D Dam Break · Local Refinement",
        "description"=>"Open Scene to edit the 2× refinement box. No measurement probes.", "spec"=>refined))
    tank = deepcopy(only(t["spec"] for t in templates if t["id"] == "wave_tank_2d"))
    tank["simulationName"] = "RegularWavePaddle2D"
    tank["simulationTime"] = 8.0
    paddle = only(s for s in tank["shapes"] if s["id"] == "piston")
    paddle["motion"] = Dict{String,Any}("mode"=>"prescribed", "wavePaddle"=>true, "waveHeight"=>0.06,
        "wavePeriod"=>1.2, "waveDepth"=>0.4, "waveRamp"=>1.2, "waveOrder"=>2,
        "waveDirection"=>"+X", "startTime"=>0.0, "duration"=>8.0)
    push!(templates, Dict("id"=>"wave_paddle_2d", "title"=>"2D Wave Paddle · Regular Waves",
        "description"=>"Second-order piston with a sloping beach and three wave gauges.", "spec"=>tank))
    for t in templates
        haskey(t, "category") || (t["category"] = "starter")
    end
    append!(templates, _spheric_validation_templates())
    base_templates = copy(templates)
    append!(templates, _isph_ported_templates(base_templates))
    append!(templates, _wcsph_salih_ported_templates(base_templates))
    return templates
end

const MAX_BUILDER_ISPH_BATCH = 5
const MAX_BUILDER_WCSPH_BATCH = 5

function _isph_ported_templates(base_templates::AbstractVector)
    enclosed_ids = Set(("lid_driven_cavity_2d", "spheric_test_03", "spheric_test_06", "spheric_test_22"))
    ported = Dict{String, Any}[]
    for t in base_templates
        base_id = _get_str(t, "id", "")
        raw_spec = get(t, "spec", nothing)
        raw_spec isa AbstractDict || continue
        shapes = get(raw_spec, "shapes", Any[])
        (shapes isa AbstractVector && !isempty(shapes)) || continue
        inlet = get(raw_spec, "inlet", nothing)
        if inlet isa AbstractDict && lowercase(_get_str(inlet, "mode", "off")) == "spinning"
            continue
        end

        spec = deepcopy(raw_spec)
        dims = _get_int(spec, "dimensions", 2)
        sim_name = _get_str(spec, "simulationName", "SPHCase")
        endswith(sim_name, "_ISPH") || (spec["simulationName"] = sim_name * "_ISPH")
        spec["timeStepping"] = "ISPHTimeStepping"
        spec["densityDiffusion"] = Dict{String, Any}("type" => "ZeroDensityDiffusion")
        spec["shiftingMode"] = "NoShifting"
        delete!(spec, "divergenceCleaning")
        delete!(spec, "conservativePressure")

        bmode = _get_str(spec, "boundaryMode", "NoMDBC")
        if bmode in ("SalihBC", "DBCPlus", "DBCPlusImpedance", "UpdatedMDBCWithImpedance",
                     "FreeSlipMDBCNoPenetration", "UpdatedMDBCNoPenetration")
            spec["boundaryMode"] = "SimpleMDBC"
        end

        gpu_cfg = get!(Dict{String, Any}, spec, "gpu")
        gpu_cfg["tensileInstabilityControl"] = false
        has_inlet = inlet isa AbstractDict && lowercase(_get_str(inlet, "mode", "off")) != "off"
        gpu_cfg["rebuildSkin"] = has_inlet ? 0.0 : 0.04

        if !(haskey(spec, "isph") && spec["isph"] isa AbstractDict &&
             _get_str(raw_spec, "timeStepping", "") == "ISPHTimeStepping")
            is_enclosed = base_id in enclosed_ids
            spec["isph"] = if is_enclosed
                Dict{String, Any}(
                    "rtol" => 1e-3,
                    "maxiter" => 100,
                    "free_surface" => false,
                    "free_surface_detection" => "kernel_sum",
                    "density_invariant" => false,
                    "boundary_pressure_bc" => base_id == "spheric_test_06" ? "adami" : "neumann",
                    "preconditioner" => "auto",
                    "shifting_strength" => base_id == "spheric_test_22" ? 0.0 : 0.5,
                    "max_shift_fraction" => 0.05,
                    "pressure_incremental" => true,
                )
            else
                is_hydrostatic = occursin("still", base_id) || occursin("hydrostatic", base_id)
                Dict{String, Any}(
                    "rtol" => dims == 2 ? 1.5e-3 : 2e-3,
                    "maxiter" => 120,
                    "free_surface" => true,
                    "free_surface_detection" => "geometric",
                    "density_invariant" => true,
                    "boundary_pressure_bc" => "adami",
                    "preconditioner" => "auto",
                    "shifting_strength" => 0.2,
                    "max_shift_fraction" => 0.05,
                    "pressure_incremental" => true,
                )
            end
        end

        base_cat = _get_str(t, "category", "starter")
        isph_group = if base_cat == "validation"
            "SPHERIC Validation (ISPH)"
        elseif dims == 3
            "3D Free-Surface & Hulls"
        elseif base_id in enclosed_ids || has_inlet
            "2D Enclosed & Open-Boundary"
        else
            "2D Free-Surface & Waves"
        end

        push!(ported, Dict{String, Any}(
            "id" => "isph_" * base_id,
            "category" => "isph",
            "group" => isph_group,
            "title" => "ISPH · " * _get_str(t, "title", base_id),
            "description" => "Ported ISPH preset: " * _get_str(t, "description", ""),
            "spec" => spec,
        ))
    end
    return ported
end

function _wcsph_salih_ported_templates(base_templates::AbstractVector)
    enclosed_ids = Set(("lid_driven_cavity_2d", "spheric_test_03", "spheric_test_06", "spheric_test_22"))
    cavity_ids = Set(("lid_driven_cavity_2d", "spheric_test_03"))
    ported = Dict{String, Any}[]
    for t in base_templates
        base_id = _get_str(t, "id", "")
        raw_spec = get(t, "spec", nothing)
        raw_spec isa AbstractDict || continue
        shapes = get(raw_spec, "shapes", Any[])
        (shapes isa AbstractVector && !isempty(shapes)) || continue
        inlet = get(raw_spec, "inlet", nothing)
        if inlet isa AbstractDict && lowercase(_get_str(inlet, "mode", "off")) == "spinning"
            continue
        end

        spec = deepcopy(raw_spec)
        dims = _get_int(spec, "dimensions", 2)
        sim_name = _get_str(spec, "simulationName", "SPHCase")
        endswith(sim_name, "_WCSPH") || (spec["simulationName"] = sim_name * "_WCSPH")
        spec["timeStepping"] = "SymplecticTimeStepping"
        spec["shiftingMode"] = "NoShifting"
        delete!(spec, "isph")
        delete!(spec, "divergenceCleaning")

        periodic = get(spec, "periodicity", nothing)
        is_periodic_box = periodic isa AbstractDict && lowercase(_get_str(periodic, "mode", "off")) == "box"
        has_refinement = haskey(spec, "refinement") && spec["refinement"] !== nothing
        spec["boundaryMode"] = is_periodic_box ? "NoMDBC" : "SalihBC"

        is_enclosed = base_id in enclosed_ids
        spec["densityDiffusion"] = Dict{String, Any}(
            "type" => is_enclosed ? "AntuonoDensityDiffusion" : "LinearDensityDiffusion",
        )

        gpu_cfg = get!(Dict{String, Any}, spec, "gpu")
        gpu_cfg["tensileInstabilityControl"] = false
        gpu_cfg["cacheInteractionFields"] = !has_refinement && dims == 2
        gpu_cfg["boundaryForces"] = false
        gpu_cfg["fuseCorrector"] = !has_refinement
        gpu_cfg["rebuildSkin"] = 0.0

        if !has_refinement
            spec["conservativePressure"] = if is_enclosed
                is_cavity = base_id in cavity_ids
                is_tgv = base_id == "spheric_test_22"
                Dict{String, Any}(
                    "enabled" => true,
                    "iterations" => 2,
                    "solveEvery" => 2,
                    "freeSurfaceThreshold" => 0.0,
                    "maxCorrectionRatio" => 0.5,
                    "applyToDensity" => false,
                    "bulkViscosity" => 0.15,
                    "shiftingPressureCoeff" => 0.001,
                    "shiftingFlowCoeff" => is_tgv ? 16.0 : 12.0,
                    "shiftingMode" => "conservative_ale",
                    "regularization" => 0.0,
                    "regularizationRadius" => 0.85,
                    "regularizationDamping" => 0.0,
                    "pressureProjection" => is_cavity ? 2.0 : 0.0,
                    "pressureProjectionEvery" => 8,
                    "pressureProjectionIterations" => 4,
                    "pressureProjectionCoarse" => true,
                    "pressureProjectionScreen" => 20.0,
                    "conservativeViscosity" => 0.0,
                    "salihConsistentOperators" => !is_periodic_box,
                    "velocityFilter" => 0.0,
                )
            else
                Dict{String, Any}(
                    "enabled" => true,
                    "iterations" => 2,
                    "solveEvery" => 2,
                    "freeSurfaceThreshold" => 0.85,
                    "maxCorrectionRatio" => 0.5,
                    "applyToDensity" => false,
                    "bulkViscosity" => 0.15,
                    "shiftingPressureCoeff" => 0.0005,
                    "shiftingFlowCoeff" => 8.0,
                    "shiftingMode" => "conservative_ale",
                    "regularization" => 0.0,
                    "regularizationRadius" => 0.85,
                    "regularizationDamping" => 0.0,
                    "conservativeViscosity" => 0.0,
                    "salihConsistentOperators" => true,
                    "velocityFilter" => 0.0,
                    "edgeWeight" => "kernel",
                )
            end
        else
            delete!(spec, "conservativePressure")
        end

        has_inlet = inlet isa AbstractDict && lowercase(_get_str(inlet, "mode", "off")) != "off"
        base_cat = _get_str(t, "category", "starter")
        wcsph_group = if base_cat == "validation"
            "SPHERIC Validation (SalihBC WCSPH)"
        elseif dims == 3
            "3D Free-Surface & Hulls"
        elseif is_enclosed || has_inlet
            "2D Enclosed & Open-Boundary"
        else
            "2D Free-Surface & Waves"
        end

        push!(ported, Dict{String, Any}(
            "id" => "wcsph_salih_" * base_id,
            "category" => "wcsph_salih",
            "group" => wcsph_group,
            "title" => "WCSPH (SalihBC) · " * _get_str(t, "title", base_id),
            "description" => "Improved WCSPH (SalihBC + ConservativePressure): " * _get_str(t, "description", ""),
            "spec" => spec,
        ))
    end
    return ported
end

function run_builder_batch!(viewer, raw_cases::AbstractVector)
    n = length(raw_cases)
    (1 <= n <= MAX_BUILDER_ISPH_BATCH) || throw(ArgumentError(
        "Select between 1 and $(MAX_BUILDER_ISPH_BATCH) ISPH cases at a time (got $n).",
    ))
    root = _sph_root()
    built_list = map(enumerate(raw_cases)) do (k, item)
        item isa AbstractDict || throw(ArgumentError("Batch entry $k must be a case specification object."))
        b = _build_simulation_objects(item)
        if b.sim_dual_gpu !== nothing &&
                !b.sim_dual_gpu.fallback_single_gpu &&
                !b.sim_dual_gpu.virtual_single_gpu &&
                !(root.CUDA.functional() && length(root.CUDA.devices()) >= 2)
            throw(ArgumentError("Dual-GPU mode in '$(b.sim_name)' requires two visible CUDA devices."))
        end
        b
    end
    first_spec_json = viewer === nothing ? nothing : _encode_json(raw_cases[1])
    total_pts = sum(b -> b.total_n, built_list)
    batch_kind = all(b -> b.sim_ts isa root.ISPHTimeStepping, built_list) ? "ISPH" :
        all(b -> !(b.sim_ts isa root.ISPHTimeStepping), built_list) ? "WCSPH" : "SPH"
    batch_title = n == 1 ? built_list[1].sim_name : "$(batch_kind) Batch (1/$n · $(built_list[1].sim_name))"

    run_id = lock(BUILDER_RUN_STATE.lock) do
        if BUILDER_RUN_STATE.running[]
            throw(ArgumentError("A simulation ('$(BUILDER_RUN_STATE.simulationName)') is already running. Wait for it to finish before launching another."))
        end
        if viewer !== nothing
            lock(viewer.msg_lock) do
                viewer.builder_setup_json = first_spec_json
            end
        end
        BUILDER_RUN_STATE.running[] = true
        BUILDER_RUN_STATE.cancel_requested[] = false
        BUILDER_RUN_STATE.cancelled = false
        BUILDER_RUN_STATE.viewer = viewer
        BUILDER_RUN_STATE.simulationName = batch_title
        BUILDER_RUN_STATE.lastError = nothing
        BUILDER_RUN_STATE.saveLocation = built_list[1].save_dir
        BUILDER_RUN_STATE.startedAt = string(Dates.now())
        BUILDER_RUN_STATE.particleCount = built_list[1].total_n
        BUILDER_RUN_STATE.run_id += 1
    end

    t = Threads.@spawn begin
        cancelled = false
        try
            task_local_storage(:sph_builder_cancel, BUILDER_RUN_STATE.cancel_requested)
            for (k, b) in enumerate(built_list)
                BUILDER_RUN_STATE.cancel_requested[] && (cancelled = true; break)
                lock(BUILDER_RUN_STATE.lock) do
                    BUILDER_RUN_STATE.simulationName = n == 1 ? b.sim_name : "$(batch_kind) Batch ($k/$n · $(b.sim_name))"
                    BUILDER_RUN_STATE.saveLocation = b.save_dir
                    BUILDER_RUN_STATE.particleCount = b.total_n
                end
                if _run_one_case(viewer, b)
                    cancelled = true
                    break
                end
                root.CUDA.functional() && root.CUDA.reclaim()
            end
        catch err
            msg = sprint(showerror, err)
            @error "CaseBuilder batch simulation failed" exception = (err, catch_backtrace())
            lock(BUILDER_RUN_STATE.lock) do
                BUILDER_RUN_STATE.lastError = msg
            end
        finally
            lock(BUILDER_RUN_STATE.lock) do
                BUILDER_RUN_STATE.running[] = false
                BUILDER_RUN_STATE.cancelled = cancelled
                BUILDER_RUN_STATE.viewer = nothing
            end
        end
    end

    lock(BUILDER_RUN_STATE.lock) do
        BUILDER_RUN_STATE.run_id == run_id && (BUILDER_RUN_STATE.task = t)
    end

    pm = parentmodule(@__MODULE__)
    viewer_url = (viewer !== nothing && isdefined(pm, :live_viewer_url)) ? pm.live_viewer_url(viewer) : "/"
    return Dict{String, Any}(
        "started" => true,
        "runId" => run_id,
        "batchCount" => n,
        "simulationName" => batch_title,
        "particleCount" => total_pts,
        "saveLocation" => built_list[1].save_dir,
        "viewerUrl" => viewer_url,
    )
end

function _spheric_validation_templates()
    val = Dict{String, Any}[]

    # SPHERIC Test 02: 3D Dam Break with Box Obstacle (MARIN / Kleefsman et al. 2005)
    push!(val, Dict{String, Any}(
        "id" => "spheric_test_02",
        "category" => "validation",
        "title" => "SPHERIC 02 · 3D Dam Break Obstacle (MARIN)",
        "description" => "3D dam break impacting a box obstacle vs MARIN / Kleefsman et al. (2005), with pressure and water-column probes.",
        "spec" => Dict{String, Any}(
            "simulationName" => "SPHERIC02_DamBreak3D",
            "dimensions" => 3,
            "floatType" => "Float32",
            "dx" => 0.02,
            "simulationTime" => 6.0,
            "outputTimes" => 0.02,
            "saveLocation" => "",
            "constants" => _base_constants(; c0 = round(16.0 * sqrt(9.81 * 0.55); digits = 2), cfl = 0.2),
            "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.3, "h" => nothing),
            "boundaryMode" => "UpdatedMDBC",
            "viscosity" => Dict{String, Any}("type" => "ArtificialViscosity", "alpha" => 0.02, "boundaryFactor" => 1.0),
            "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
            "shiftingMode" => "NoShifting",
            "timeStepping" => "SymplecticTimeStepping",
            "gpu" => _base_gpu_cfg(),
            "shapes" => Any[
                Dict{String, Any}(
                    "id" => "walls", "name" => "Tank Walls", "type" => "Fixed", "groupMarker" => 1,
                    "kind" => "polyline",
                    "points" => Any[Any[0.0, 0.0], Any[3.22, 0.0], Any[3.22, 1.0], Any[0.0, 1.0]],
                    "closed" => true, "thickness" => 0.08, "side" => "outward",
                    "zMin" => -0.08, "zMax" => 1.0,
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "auto",
                ),
                Dict{String, Any}(
                    "id" => "floor", "name" => "Tank Floor", "type" => "Fixed", "groupMarker" => 1,
                    "kind" => "rectangle", "x" => -0.08, "y" => -0.08, "width" => 3.38, "height" => 1.16,
                    "zMin" => -0.08, "zMax" => 0.0,
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "auto",
                ),
                Dict{String, Any}(
                    "id" => "obstacle", "name" => "Box Obstacle", "type" => "Fixed", "groupMarker" => 2,
                    "kind" => "rectangle", "x" => 2.3955, "y" => 0.2985, "width" => 0.161, "height" => 0.403,
                    "zMin" => 0.0, "zMax" => 0.161,
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "outward",
                ),
                Dict{String, Any}(
                    "id" => "water", "name" => "Water Column", "type" => "Fluid", "groupMarker" => 3,
                    "kind" => "rectangle", "x" => 0.04, "y" => 0.04, "width" => 1.188, "height" => 0.92,
                    "zMin" => 0.04, "zMax" => 0.55,
                    "sampling" => "lattice", "includeSurface" => false, "hydrostatic" => true, "waterLevel" => 0.55,
                ),
            ],
            "probes" => Any[
                Dict{String, Any}("id" => "p1", "name" => "P1", "probeType" => "pressure", "x" => 2.3955, "y" => 0.5, "z" => 0.021),
                Dict{String, Any}("id" => "h2", "name" => "H2", "probeType" => "water_column", "x" => 2.228, "y" => 0.5, "z" => 0.0),
                Dict{String, Any}("id" => "h4", "name" => "H4", "probeType" => "water_column", "x" => 0.582, "y" => 0.5, "z" => 0.0),
            ],
        ),
    ))

    # SPHERIC Test 03: 2D Lid-Driven Cavity (Ghia et al. 1982, Re = 1000)
    push!(val, Dict{String, Any}(
        "id" => "spheric_test_03",
        "category" => "validation",
        "title" => "SPHERIC 03 · 2D Lid-Driven Cavity (Re=1000)",
        "description" => "2D lid-driven square cavity without gravity vs Ghia et al. (1982) at Re = 1000.",
        "spec" => Dict{String, Any}(
            "simulationName" => "SPHERIC03_LidDrivenCavity",
            "dimensions" => 2,
            "floatType" => "Float32",
            "dx" => 0.01,
            "simulationTime" => 35.0,
            "outputTimes" => 0.2,
            "saveLocation" => "",
            "constants" => _base_constants(; g = 0.0, c0 = 10.0, cfl = 0.2),
            "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.3, "h" => nothing),
            "boundaryMode" => "SimpleMDBC",
            "viscosity" => Dict{String, Any}("type" => "Laminar", "nu0" => 0.001),
            "densityDiffusion" => Dict{String, Any}("type" => "ZeroGravityLinearDensityDiffusion"),
            "shiftingMode" => "ConsistentShifting",
            "timeStepping" => "SymplecticTimeStepping",
            "gpu" => _base_gpu_cfg(),
            "shapes" => Any[
                Dict{String, Any}(
                    "id" => "walls", "name" => "Cavity Walls", "type" => "Fixed", "groupMarker" => 1,
                    "kind" => "polyline",
                    "points" => Any[Any[0.0, 1.0], Any[0.0, 0.0], Any[1.0, 0.0], Any[1.0, 1.0]],
                    "closed" => false, "thickness" => 0.04, "side" => "right",
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "auto",
                ),
                Dict{String, Any}(
                    "id" => "lid", "name" => "Moving Lid", "type" => "Moving", "groupMarker" => 2,
                    "kind" => "rectangle", "x" => -0.04, "y" => 1.0, "width" => 1.08, "height" => 0.04,
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "auto",
                    "motion" => Dict{String, Any}("mode" => "linear", "velocity" => 1.0, "startTime" => 0.0, "duration" => 20.0, "dirX" => 1.0, "dirY" => 0.0, "moveParticles" => false),
                ),
                Dict{String, Any}(
                    "id" => "fluid", "name" => "Cavity Fluid", "type" => "Fluid", "groupMarker" => 3,
                    "kind" => "rectangle", "x" => 0.01, "y" => 0.01, "width" => 0.98, "height" => 0.98,
                    "sampling" => "lattice", "includeSurface" => false, "hydrostatic" => false,
                ),
            ],
            "probes" => Any[
                Dict{String, Any}("id" => "vc", "name" => "CenterVel", "probeType" => "velocity", "x" => 0.5, "y" => 0.5),
            ],
        ),
    ))

    # SPHERIC Test 05: 2D Wet-Bed Dam Break (Janosi et al. 2004)
    push!(val, Dict{String, Any}(
        "id" => "spheric_test_05",
        "category" => "validation",
        "title" => "SPHERIC 05 · 2D Wet-Bed Dam Break (Janosi 2004)",
        "description" => "2D dam break over a shallow wet bed (d = 18 mm) with rising gate vs Janosi et al. (2004).",
        "spec" => Dict{String, Any}(
            "simulationName" => "SPHERIC05_WetBedDamBreak",
            "dimensions" => 2,
            "floatType" => "Float32",
            "dx" => 0.002,
            "simulationTime" => 0.56,
            "outputTimes" => 0.01,
            "saveLocation" => "",
            "constants" => _base_constants(; c0 = round(20.0 * sqrt(9.81 * 0.15); digits = 2), cfl = 0.2),
            "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.3, "h" => nothing),
            "boundaryMode" => "NoMDBC",
            "viscosity" => Dict{String, Any}("type" => "ArtificialViscosity", "alpha" => 0.01, "boundaryFactor" => 1.0),
            "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
            "shiftingMode" => "NoShifting",
            "timeStepping" => "SymplecticTimeStepping",
            "gpu" => _base_gpu_cfg(),
            "shapes" => Any[
                Dict{String, Any}(
                    "id" => "tank", "name" => "Flume Tank", "type" => "Fixed", "groupMarker" => 1,
                    "kind" => "polyline",
                    "points" => Any[Any[0.0, 0.25], Any[0.0, 0.0], Any[2.0, 0.0], Any[2.0, 0.25]],
                    "closed" => false, "thickness" => 0.02, "side" => "right",
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "auto",
                ),
                Dict{String, Any}(
                    "id" => "gate", "name" => "Rising Gate", "type" => "Moving", "groupMarker" => 2,
                    "kind" => "rectangle", "x" => 0.38, "y" => 0.005, "width" => 0.015, "height" => 0.20,
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "outward",
                    "motion" => Dict{String, Any}("mode" => "linear", "velocity" => 1.5, "startTime" => 0.0, "duration" => 0.25, "dirX" => 0.0, "dirY" => 1.0, "moveParticles" => true),
                ),
                Dict{String, Any}(
                    "id" => "reservoir", "name" => "Reservoir Water", "type" => "Fluid", "groupMarker" => 3,
                    "kind" => "rectangle", "x" => 0.005, "y" => 0.005, "width" => 0.37, "height" => 0.145,
                    "sampling" => "lattice", "includeSurface" => false, "hydrostatic" => true, "waterLevel" => 0.15,
                ),
                Dict{String, Any}(
                    "id" => "wetbed", "name" => "Wet Bed Layer", "type" => "Fluid", "groupMarker" => 3,
                    "kind" => "rectangle", "x" => 0.40, "y" => 0.005, "width" => 1.59, "height" => 0.018,
                    "sampling" => "lattice", "includeSurface" => false, "hydrostatic" => true, "waterLevel" => 0.023,
                ),
            ],
            "probes" => Any[
                Dict{String, Any}("id" => "w1", "name" => "Wave_x08", "probeType" => "water_column", "x" => 0.8, "y" => 0.0),
                Dict{String, Any}("id" => "w2", "name" => "Wave_x12", "probeType" => "water_column", "x" => 1.2, "y" => 0.0),
            ],
        ),
    ))

    # SPHERIC Test 06: 2D Moving Square (Re = 100)
    push!(val, Dict{String, Any}(
        "id" => "spheric_test_06",
        "category" => "validation",
        "title" => "SPHERIC 06 · 2D Moving Square (Re=100)",
        "description" => "2D square body translating through a closed viscous tank at Re = 100 without gravity.",
        "spec" => Dict{String, Any}(
            "simulationName" => "SPHERIC06_MovingSquare",
            "dimensions" => 2,
            "floatType" => "Float32",
            "dx" => 0.0125,
            "simulationTime" => 8.0,
            "outputTimes" => 0.05,
            "saveLocation" => "",
            "constants" => _base_constants(; g = 0.0, c0 = 10.0, cfl = 0.2),
            "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 2.0, "h" => nothing),
            "boundaryMode" => "NoMDBC",
            "viscosity" => Dict{String, Any}("type" => "Laminar", "nu0" => 0.01),
            "densityDiffusion" => Dict{String, Any}("type" => "ZeroGravityLinearDensityDiffusion"),
            "shiftingMode" => "ConsistentShifting",
            "timeStepping" => "ISPHTimeStepping",
            "gpu" => _base_gpu_cfg(),
            "shapes" => Any[
                Dict{String, Any}(
                    "id" => "tank", "name" => "Closed Tank", "type" => "Fixed", "groupMarker" => 1,
                    "kind" => "polyline",
                    "points" => Any[Any[0.0, 0.0], Any[10.0, 0.0], Any[10.0, 5.0], Any[0.0, 5.0]],
                    "closed" => true, "thickness" => 0.2, "side" => "outward",
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "auto",
                ),
                Dict{String, Any}(
                    "id" => "square", "name" => "Moving Square", "type" => "Moving", "groupMarker" => 2,
                    "kind" => "rectangle", "x" => 1.0, "y" => 2.0, "width" => 1.0, "height" => 1.0,
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "outward",
                    "motion" => Dict{String, Any}("mode" => "linear", "velocity" => 1.0, "startTime" => 0.0, "duration" => 8.0, "dirX" => 1.0, "dirY" => 0.0, "moveParticles" => true),
                ),
                Dict{String, Any}(
                    "id" => "fluid", "name" => "Tank Fluid", "type" => "Fluid", "groupMarker" => 3,
                    "kind" => "rectangle", "x" => 0.05, "y" => 0.05, "width" => 9.9, "height" => 4.9,
                    "sampling" => "lattice", "includeSurface" => false, "hydrostatic" => false,
                ),
            ],
            "probes" => Any[],
        ),
    ))

    # SPHERIC Test 10: 2D Rolling Sloshing Tank Impact
    push!(val, Dict{String, Any}(
        "id" => "spheric_test_10",
        "category" => "validation",
        "title" => "SPHERIC 10 · 2D Sloshing Tank Impact",
        "description" => "2D rolling sloshing tank with prescribed sinusoidal rotation and impact wall pressure sensor.",
        "spec" => Dict{String, Any}(
            "simulationName" => "SPHERIC10_SloshingImpact",
            "dimensions" => 2,
            "floatType" => "Float32",
            "dx" => 0.002,
            "simulationTime" => 6.5,
            "outputTimes" => 0.02,
            "saveLocation" => "",
            "constants" => _base_constants(; rho0 = 998.0, c0 = round(20.0 * sqrt(9.81 * 0.093); digits = 2), cfl = 0.2),
            "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.3, "h" => nothing),
            "boundaryMode" => "UpdatedMDBC",
            "viscosity" => Dict{String, Any}("type" => "Laminar", "nu0" => 1.03e-6),
            "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
            "shiftingMode" => "NoShifting",
            "timeStepping" => "SymplecticTimeStepping",
            "gpu" => _base_gpu_cfg(),
            "shapes" => Any[
                Dict{String, Any}(
                    "id" => "tank", "name" => "Rolling Tank", "type" => "Moving", "groupMarker" => 1,
                    "kind" => "polyline",
                    "points" => Any[Any[-0.45, 0.0], Any[0.45, 0.0], Any[0.45, 0.508], Any[-0.45, 0.508]],
                    "closed" => true, "thickness" => 0.016, "side" => "outward",
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "auto",
                    "motion" => Dict{String, Any}(
                        "mode" => "prescribed", "startTime" => 0.0, "duration" => 4.0,
                        "center" => Any[0.0, 0.184],
                        "translationMode" => "none",
                        "rotationMode" => "sinusoidal", "rotAmplitude" => 0.0698, "rotFrequency" => 0.52, "rotPhase" => 0.0,
                    ),
                ),
                Dict{String, Any}(
                    "id" => "water", "name" => "Water Layer", "type" => "Fluid", "groupMarker" => 2,
                    "kind" => "rectangle", "x" => -0.446, "y" => 0.004, "width" => 0.892, "height" => 0.093,
                    "sampling" => "lattice", "includeSurface" => false, "hydrostatic" => true, "waterLevel" => 0.093,
                ),
            ],
            "probes" => Any[
                Dict{String, Any}("id" => "p1", "name" => "ImpactSensor", "probeType" => "pressure", "x" => -0.442, "y" => 0.093),
            ],
        ),
    ))

    # SPHERIC Test 12: 2D Floating Body in Waves (Hadzic et al. 2005)
    push!(val, Dict{String, Any}(
        "id" => "spheric_test_12",
        "category" => "validation",
        "title" => "SPHERIC 12 · 2D Floating Body in Waves",
        "description" => "2D wave flume with oscillating wavemaker paddle and freely floating rectangular box (Hadzic et al. 2005).",
        "spec" => Dict{String, Any}(
            "simulationName" => "SPHERIC12_FloatingWaves",
            "dimensions" => 2,
            "floatType" => "Float32",
            "dx" => 0.004,
            "simulationTime" => 10.0,
            "outputTimes" => 0.02,
            "saveLocation" => "",
            "constants" => _base_constants(; c0 = 25.0, cfl = 0.2),
            "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.3, "h" => nothing),
            "boundaryMode" => "NoMDBC",
            "viscosity" => Dict{String, Any}("type" => "ArtificialViscosity", "alpha" => 0.01, "boundaryFactor" => 1.0),
            "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
            "shiftingMode" => "NoShifting",
            "timeStepping" => "SymplecticTimeStepping",
            "gpu" => _base_gpu_cfg(),
            "shapes" => Any[
                Dict{String, Any}(
                    "id" => "flume", "name" => "Wave Flume", "type" => "Fixed", "groupMarker" => 1,
                    "kind" => "polyline",
                    "points" => Any[Any[0.0, 0.7], Any[0.0, 0.0], Any[4.5, 0.0], Any[5.5, 0.7]],
                    "closed" => false, "thickness" => 0.04, "side" => "right",
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "auto",
                ),
                Dict{String, Any}(
                    "id" => "paddle", "name" => "Wavemaker Paddle", "type" => "Moving", "groupMarker" => 2,
                    "kind" => "rectangle", "x" => 0.12, "y" => 0.01, "width" => 0.03, "height" => 0.65,
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "outward",
                    "motion" => Dict{String, Any}(
                        "mode" => "prescribed", "startTime" => 0.0, "duration" => 5.0,
                        "center" => Any[0.135, 0.335],
                        "translationMode" => "sinusoidal", "transAmplitude" => Any[0.04, 0.0], "transFrequency" => 1.0, "transPhase" => 0.0,
                        "rotationMode" => "none",
                    ),
                ),
                Dict{String, Any}(
                    "id" => "box", "name" => "Floating Box", "type" => "Floating", "groupMarker" => 3,
                    "kind" => "rectangle", "x" => 2.1, "y" => 0.35, "width" => 0.10, "height" => 0.05,
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "outward",
                    "floating" => Dict{String, Any}("relativeWeight" => 0.68, "pauseTime" => 0.0, "constraintMode" => "free"),
                ),
                Dict{String, Any}(
                    "id" => "water", "name" => "Flume Water", "type" => "Fluid", "groupMarker" => 4,
                    "kind" => "rectangle", "x" => 0.16, "y" => 0.01, "width" => 4.34, "height" => 0.39,
                    "sampling" => "lattice", "includeSurface" => false, "hydrostatic" => true, "waterLevel" => 0.40,
                ),
            ],
            "probes" => Any[
                Dict{String, Any}("id" => "wg1", "name" => "WaveGauge", "probeType" => "water_column", "x" => 1.5, "y" => 0.0),
            ],
        ),
    ))

    # SPHERIC Test 14: 2D Free Heave of Rounded Float
    push!(val, Dict{String, Any}(
        "id" => "spheric_test_14",
        "category" => "validation",
        "title" => "SPHERIC 14 · 2D Free Heave Float",
        "description" => "2D planar free heave decay of a floating cylinder released above equilibrium.",
        "spec" => Dict{String, Any}(
            "simulationName" => "SPHERIC14_FreeHeave2D",
            "dimensions" => 2,
            "floatType" => "Float32",
            "dx" => 0.0125,
            "simulationTime" => 4.0,
            "outputTimes" => 0.02,
            "saveLocation" => "",
            "constants" => _base_constants(; c0 = 25.0, cfl = 0.2),
            "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "explicit", "hFactor" => 1.3, "h" => 1.3 * 0.0125),
            "boundaryMode" => "UpdatedMDBC",
            "viscosity" => Dict{String, Any}("type" => "ArtificialViscosity", "alpha" => 0.01, "boundaryFactor" => 1.0),
            "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
            "shiftingMode" => "NoShifting",
            "timeStepping" => "SymplecticTimeStepping",
            "gpu" => _base_gpu_cfg(),
            "shapes" => Any[
                Dict{String, Any}(
                    "id" => "tank", "name" => "Heave Tank", "type" => "Fixed", "groupMarker" => 1,
                    "kind" => "polyline",
                    "points" => Any[Any[-1.2, 1.4], Any[-1.2, 0.0], Any[1.2, 0.0], Any[1.2, 1.4]],
                    "closed" => false, "thickness" => 0.08, "side" => "right",
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "auto",
                ),
                Dict{String, Any}(
                    "id" => "float", "name" => "Heaving Float", "type" => "Floating", "groupMarker" => 2,
                    "kind" => "circle", "cx" => 0.0, "cy" => 0.92, "radius" => 0.16,
                    "sampling" => "conforming", "layers" => 3, "includeSurface" => true, "hydrostatic" => false, "normalMode" => "outward",
                    "floating" => Dict{String, Any}(
                        "relativeWeight" => 0.5, "pauseTime" => 0.0,
                        "constraintMode" => "components",
                        "translationLocks" => Any[true, false], "rotationLocks" => Any[true],
                    ),
                ),
                Dict{String, Any}(
                    "id" => "water", "name" => "Tank Water", "type" => "Fluid", "groupMarker" => 3,
                    "kind" => "rectangle", "x" => -1.18, "y" => 0.02, "width" => 2.36, "height" => 0.88,
                    "sampling" => "lattice", "includeSurface" => false, "hydrostatic" => true, "waterLevel" => 0.90,
                ),
            ],
            "probes" => Any[
                Dict{String, Any}("id" => "wg", "name" => "RadiatedWave", "probeType" => "water_column", "x" => 0.6, "y" => 0.0),
            ],
        ),
    ))

    # SPHERIC Test 22: 2D Taylor-Green Vortex (Bi-Periodic Torus)
    push!(val, Dict{String, Any}(
        "id" => "spheric_test_22",
        "category" => "validation",
        "title" => "SPHERIC 22 · 2D Taylor-Green Vortex (Periodic)",
        "description" => "2D weakly-compressible Taylor-Green vortex on a bi-periodic unit torus (Re = 100).",
        "spec" => Dict{String, Any}(
            "simulationName" => "SPHERIC22_TaylorGreen",
            "dimensions" => 2,
            "floatType" => "Float32",
            "dx" => 0.01,
            "simulationTime" => 1.5,
            "outputTimes" => 0.05,
            "saveLocation" => "",
            "constants" => _base_constants(; g = 0.0, c0 = 10.0, cfl = 0.2),
            "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 2.0, "h" => nothing),
            "boundaryMode" => "NoMDBC",
            "viscosity" => Dict{String, Any}("type" => "Laminar", "nu0" => 0.01),
            "densityDiffusion" => Dict{String, Any}("type" => "ZeroDensityDiffusion"),
            "shiftingMode" => "NoShifting",
            "timeStepping" => "ISPHTimeStepping",
            "isph" => Dict{String, Any}("pressure_gradient" => "difference"),
            "initialField" => Dict{String, Any}(
                "mode" => "taylor_green",
                "U0" => 1.0,
                "L" => 1.0,
                "Re" => 100.0,
                "Ma" => 0.1,
                "weaklyCompressible" => false,
            ),
            "periodicity" => Dict{String, Any}(
                "mode" => "box",
                "x" => Dict{String, Any}("min" => 0.0, "max" => 1.0, "shift" => 0.0),
                "y" => Dict{String, Any}("min" => 0.0, "max" => 1.0, "shift" => 0.0),
            ),
            "gpu" => _base_gpu_cfg(; tic = false),
            "shapes" => Any[
                Dict{String, Any}(
                    "id" => "fluid", "name" => "Periodic Fluid", "type" => "Fluid", "groupMarker" => 1,
                    "kind" => "rectangle", "x" => 0.005, "y" => 0.005, "width" => 0.99, "height" => 0.99,
                    "sampling" => "lattice", "includeSurface" => false, "hydrostatic" => false,
                ),
            ],
            "probes" => Any[
                Dict{String, Any}("id" => "p_center", "name" => "P_Center", "probeType" => "pressure", "x" => 0.5, "y" => 0.5, "z" => 0.0, "method" => "shepard", "radius" => nothing),
                Dict{String, Any}("id" => "u_peak", "name" => "U_Peak", "probeType" => "velocity", "x" => 0.25, "y" => 0.0, "z" => 0.0, "method" => "shepard", "radius" => nothing),
            ],
        ),
    ))

    return val
end

const _TEMPLATES_JSON_CACHE = Ref{Union{Nothing, String}}(nothing)
function _templates_json()::String
    cached = _TEMPLATES_JSON_CACHE[]
    if cached === nothing
        cached = _encode_json(Dict{String, Any}("templates" => builder_templates()))
        _TEMPLATES_JSON_CACHE[] = cached
    end
    return cached
end

# ------------------------------------------------------------------------------
# 6b. Persistent Saved Cases (save / list / reopen / delete)
# ------------------------------------------------------------------------------
const CASES_ROOT = joinpath(dirname(@__DIR__), "output", "builder_cases")

function _saved_cases(root = CASES_ROOT)
    isdir(root) || return Dict{String, Any}[]
    entries = Tuple{Float64, Dict{String, Any}}[]
    for fname in readdir(root)
        endswith(fname, ".json") || continue
        path = joinpath(root, fname)
        isfile(path) || continue
        id = first(splitext(fname))
        mt = mtime(path)
        meta = try
            raw = parse_json(read(path, String))
            spec = raw isa AbstractDict ? get(raw, "spec", raw) : Dict{String, Any}()
            spec isa AbstractDict || (spec = Dict{String, Any}())
            shapes = get(spec, "shapes", Any[])
            Dict{String, Any}(
                "id" => id,
                "name" => _get_str(raw isa AbstractDict ? raw : spec, "name", _get_str(spec, "simulationName", id)),
                "savedAt" => _get_str(raw isa AbstractDict ? raw : Dict{String, Any}(), "savedAt", ""),
                "dimensions" => _get_int(spec, "dimensions", 2),
                "dx" => _get_f64(spec, "dx", 0.02),
                "shapeCount" => shapes isa AbstractVector ? length(shapes) : 0,
            )
        catch
            Dict{String, Any}("id" => id, "name" => id, "savedAt" => "", "dimensions" => 2, "dx" => 0.0, "shapeCount" => 0)
        end
        push!(entries, (mt, meta))
    end
    sort!(entries; by = first, rev = true)
    return [e[2] for e in entries]
end

function _saved_case_path(root, id::AbstractString)
    clean = strip(String(id))
    !isempty(clean) && all(c -> isletter(c) || isdigit(c) || c in ('_', '-'), clean) ||
        throw(ArgumentError("Invalid saved case id '$id'"))
    path = joinpath(root, "$(clean).json")
    isfile(path) || throw(ArgumentError("Saved case not found: $clean"))
    return path
end

function _save_builder_case!(spec::AbstractDict; name::AbstractString = "", root = CASES_ROOT)
    mkpath(root)
    display_name = isempty(strip(name)) ? _get_str(spec, "simulationName", "CustomSPHCase") : strip(String(name))
    id = _sanitize_ident(display_name, "CustomSPHCase")
    saved_at = Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS")
    record = Dict{String, Any}(
        "id" => id,
        "name" => display_name,
        "savedAt" => saved_at,
        "spec" => spec,
    )
    write(joinpath(root, "$(id).json"), _encode_json(record))
    shapes = get(spec, "shapes", Any[])
    return Dict{String, Any}(
        "id" => id,
        "name" => display_name,
        "savedAt" => saved_at,
        "dimensions" => _get_int(spec, "dimensions", 2),
        "dx" => _get_f64(spec, "dx", 0.02),
        "shapeCount" => shapes isa AbstractVector ? length(shapes) : 0,
    )
end

function _open_builder_case(id::AbstractString; root = CASES_ROOT)
    path = _saved_case_path(root, id)
    raw = parse_json(read(path, String))
    raw isa AbstractDict || throw(ArgumentError("Corrupted saved case file"))
    spec = get(raw, "spec", raw)
    spec isa AbstractDict || throw(ArgumentError("Saved case is missing 'spec'"))
    return Dict{String, Any}(
        "id" => strip(String(id)),
        "name" => _get_str(raw, "name", _get_str(spec, "simulationName", String(id))),
        "savedAt" => _get_str(raw, "savedAt", ""),
        "spec" => spec,
    )
end

function _delete_builder_case!(id::AbstractString; root = CASES_ROOT)
    path = _saved_case_path(root, id)
    rm(path; force = true)
    return Dict{String, Any}("deleted" => true, "id" => strip(String(id)))
end

# ------------------------------------------------------------------------------
# 6c. SPHERIC Validation Reference Data Loader (for Live Viewer overlay & RMSE)
# ------------------------------------------------------------------------------
const VALIDATION_CASES_ROOT = joinpath(dirname(@__DIR__), "validation cases")

function _validation_ref_specs()
    return [
        (; id = "spheric_02_h2", group = "SPHERIC 02 · MARIN 3D Dam Break", label = "MARIN Exp · H2 Water Height",
           file = joinpath("spheric_test_02", "reference", "marin_exp_200hz.csv"), xcol = 1, ycol = 3, xLabel = "Time (s)", yLabel = "Height (m)"),
        (; id = "spheric_02_h4", group = "SPHERIC 02 · MARIN 3D Dam Break", label = "MARIN Exp · H4 Water Height",
           file = joinpath("spheric_test_02", "reference", "marin_exp_200hz.csv"), xcol = 1, ycol = 5, xLabel = "Time (s)", yLabel = "Height (m)"),
        (; id = "spheric_02_p1", group = "SPHERIC 02 · MARIN 3D Dam Break", label = "MARIN Exp · P1 Impact Pressure",
           file = joinpath("spheric_test_02", "reference", "marin_exp_200hz.csv"), xcol = 1, ycol = 6, xLabel = "Time (s)", yLabel = "Pressure (Pa)"),
        (; id = "spheric_06_re50", group = "SPHERIC 06 · Moving Square", label = "SPHERIC 06 · Drag Force (Re=50)",
           file = joinpath("spheric_test_06", "reference", "Force_Re050.dat"), xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "Drag Force (N/m)"),
        (; id = "spheric_06_re100", group = "SPHERIC 06 · Moving Square", label = "SPHERIC 06 · Drag Force (Re=100)",
           file = joinpath("spheric_test_06", "reference", "Force_Re100.dat"), xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "Drag Force (N/m)"),
        (; id = "spheric_06_re150", group = "SPHERIC 06 · Moving Square", label = "SPHERIC 06 · Drag Force (Re=150)",
           file = joinpath("spheric_test_06", "reference", "Force_Re150.dat"), xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "Drag Force (N/m)"),
        (; id = "spheric_10_lateral_water", group = "SPHERIC 10 · Sloshing Impact", label = "CEHINAV Exp · Lateral Water P1",
           file = joinpath("spheric_test_10", "reference", "lateral_water.csv"), xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "Pressure (Pa)"),
        (; id = "spheric_10_lateral_oil", group = "SPHERIC 10 · Sloshing Impact", label = "CEHINAV Exp · Lateral Oil P1",
           file = joinpath("spheric_test_10", "reference", "lateral_oil.csv"), xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "Pressure (Pa)"),
        (; id = "spheric_10_roof_water", group = "SPHERIC 10 · Sloshing Impact", label = "CEHINAV Exp · Roof Water P3",
           file = joinpath("spheric_test_10", "reference", "roof_water.csv"), xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "Pressure (Pa)"),
        (; id = "spheric_12_elevation", group = "SPHERIC 12 · Floating Waves", label = "Hadzic Exp · Wave Elevation",
           file = joinpath("spheric_test_12", "reference", "Elevation.dat"), xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "Elevation (m)"),
        (; id = "spheric_12_heave", group = "SPHERIC 12 · Floating Waves", label = "Hadzic Exp · Box Heave",
           file = joinpath("spheric_test_12", "reference", "Motions.dat"), xcol = 1, ycol = 3, xLabel = "Time (s)", yLabel = "Heave (m)"),
        (; id = "spheric_12_rotation", group = "SPHERIC 12 · Floating Waves", label = "Hadzic Exp · Box Pitch/Roll",
           file = joinpath("spheric_test_12", "reference", "Rotation.dat"), xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "Angle (deg)"),
        (; id = "spheric_14_fl1_down", group = "SPHERIC 14 · Free Heave", label = "Exp · Float 1 (-74 mm Release)",
           file = joinpath("spheric_test_14", "reference", "Fl1-0p074.txt"), xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "Heave (m)"),
        (; id = "spheric_14_fl1_up", group = "SPHERIC 14 · Free Heave", label = "Exp · Float 1 (+76 mm Release)",
           file = joinpath("spheric_test_14", "reference", "Fl1+0p76.txt"), xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "Heave (m)"),
        (; id = "spheric_14_fl2_down", group = "SPHERIC 14 · Free Heave", label = "Exp · Float 2 (-88 mm Release)",
           file = joinpath("spheric_test_14", "reference", "Fl2-0p088.txt"), xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "Heave (m)"),
        (; id = "spheric_22_tgv_pcenter_re100", group = "SPHERIC 22 · Taylor-Green Vortex", label = "Analytical · Center Pressure p(0.5, 0.5) (Re=100)",
           file = "", xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "Pressure (Pa)"),
        (; id = "spheric_22_tgv_ke_re100", group = "SPHERIC 22 · Taylor-Green Vortex", label = "Analytical · Mean Kinetic Energy E_k (Re=100)",
           file = "", xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "E_k (J/kg)"),
        (; id = "spheric_22_tgv_re100", group = "SPHERIC 22 · Taylor-Green Vortex", label = "Analytical · Peak Velocity Decay (Re=100)",
           file = "", xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "U_max (m/s)"),
    ]
end

function _validation_ref_catalog(root = VALIDATION_CASES_ROOT)
    out = Dict{String, Any}[]
    for sp in _validation_ref_specs()
        if !isempty(sp.file) && !isfile(joinpath(root, sp.file))
            continue
        end
        push!(out, Dict{String, Any}(
            "id" => sp.id,
            "group" => sp.group,
            "label" => sp.label,
            "xLabel" => sp.xLabel,
            "yLabel" => sp.yLabel,
        ))
    end
    return out
end

function _load_validation_ref(ref_id::AbstractString; root = VALIDATION_CASES_ROOT)
    clean = strip(String(ref_id))
    idx = findfirst(s -> s.id == clean, _validation_ref_specs())
    idx === nothing && throw(ArgumentError("Unknown validation reference '$clean'"))
    sp = _validation_ref_specs()[idx]

    xs = Float64[]
    ys = Float64[]
    if sp.id == "spheric_22_tgv_re100"
        for k in 0:150
            t = 0.01 * k
            push!(xs, t)
            push!(ys, exp(-8.0 * π^2 * 0.01 * t))
        end
    elseif sp.id == "spheric_22_tgv_pcenter_re100"
        # p(0.5, 0.5, t) = 0.5 * ρ0 * U0^2 * exp(-16 π² t / Re), ρ0 = 1000, U0 = 1, Re = 100
        for k in 0:150
            t = 0.01 * k
            push!(xs, t)
            push!(ys, 500.0 * exp(-16.0 * π^2 * 0.01 * t))
        end
    elseif sp.id == "spheric_22_tgv_ke_re100"
        # Mean kinetic energy E_k(t) = 0.25 * U0^2 * exp(-16 π² t / Re), U0 = 1, Re = 100
        for k in 0:150
            t = 0.01 * k
            push!(xs, t)
            push!(ys, 0.25 * exp(-16.0 * π^2 * 0.01 * t))
        end
    else
        path = joinpath(root, sp.file)
        isfile(path) || throw(ArgumentError("Reference file not found: $(sp.file)"))
        for line in eachline(path)
            s = strip(line)
            (isempty(s) || startswith(s, '#') || startswith(s, '%')) && continue
            parts = occursin(',', s) ? split(s, ',') : split(s)
            (length(parts) >= max(sp.xcol, sp.ycol)) || continue
            xv = tryparse(Float64, strip(parts[sp.xcol]))
            yv = tryparse(Float64, strip(parts[sp.ycol]))
            if xv !== nothing && yv !== nothing && isfinite(xv) && isfinite(yv)
                push!(xs, xv)
                push!(ys, yv)
            end
        end
        # Downsample very dense experimental logs (> 1200 pts) for smooth 60fps chart rendering
        if length(xs) > 1200
            step = cld(length(xs), 1200)
            xs = xs[1:step:end]
            ys = ys[1:step:end]
        end
    end
    return Dict{String, Any}(
        "id" => sp.id,
        "label" => sp.label,
        "xLabel" => sp.xLabel,
        "yLabel" => sp.yLabel,
        "x" => xs,
        "y" => ys,
    )
end

# ------------------------------------------------------------------------------
# 7. HTTP Request Handler for `/api/builder/*`
# ------------------------------------------------------------------------------
function _send_http(sock, status::String, content_type::String, body::String)
    pm = parentmodule(@__MODULE__)
    if isdefined(pm, :_http_response) && sock isa Sockets.TCPSocket
        return pm._http_response(sock, status, content_type, body)
    end
    bytes = Vector{UInt8}(codeunits(body))
    header = "HTTP/1.1 $(status)\r\n" *
             "Content-Type: $(content_type)\r\n" *
             "Content-Length: $(length(bytes))\r\n" *
             "Cache-Control: no-cache, no-store, must-revalidate\r\n" *
             "Access-Control-Allow-Origin: *\r\n" *
             "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n" *
             "Access-Control-Allow-Headers: Content-Type, X-Builder-Delete, X-Builder-Restore\r\n" *
             "Connection: close\r\n\r\n"
    write(sock, header)
    isempty(bytes) || write(sock, bytes)
    return nothing
end

function _send_json(sock, status::String, payload)
    _send_http(sock, status, "application/json; charset=utf-8", _encode_json(payload))
end

function _parse_body_dict(body::AbstractVector{UInt8})::Dict{String, Any}
    isempty(body) && throw(ArgumentError("Request body is empty"))
    parsed = parse_json(String(body))
    parsed isa Dict{String, Any} || throw(ArgumentError("JSON body must be an object"))
    return parsed
end

"""
    handle_builder_request!(v, method, target, headers, body::AbstractVector{UInt8}, sock) -> Bool

Handle `/api/builder/*` HTTP requests. Returns `true` if handled, `false` if
`target` is not a builder API route. Never throws uncaught exceptions out to
the LiveViewer accept task.
"""
function _handle_upload_stl(payload::AbstractDict)
    root = _sph_root()
    STL = root.STLDiscretization
    content_b64 = _get_str(payload, "contentBase64", "")
    raw_path = strip(_get_str(payload, "path", ""))
    filename = strip(_get_str(payload, "filename", ""))

    stl_path = if !isempty(content_b64)
        bytes = Base64.base64decode(content_b64)
        isempty(bytes) && throw(ArgumentError("Uploaded STL file is empty"))
        upload_dir = joinpath(tempdir(), "sphexample_builder_stl")
        mkpath(upload_dir)
        base = isempty(filename) ? "uploaded.stl" : basename(filename)
        stem, ext = splitext(base)
        safe_stem = _sanitize_ident(stem, "mesh")
        safe_ext = isempty(ext) ? ".stl" : ext
        dest = joinpath(upload_dir, "$(safe_stem)_$(bytes2hex(reinterpret(UInt8, [hash(bytes)]))[1:8])$(safe_ext)")
        isfile(dest) || write(dest, bytes)
        dest
    elseif !isempty(raw_path)
        isfile(raw_path) || throw(ArgumentError("STL file not found: $raw_path"))
        abspath(raw_path)
    else
        throw(ArgumentError("Provide either 'contentBase64' or 'path'"))
    end

    closed = true
    warning_msg = ""
    mesh = try
        STL.load_stl(stl_path; check_closed = true)
    catch err
        closed = false
        warning_msg = sprint(showerror, err)
        STL.load_stl(stl_path; check_closed = false)
    end
    lo = mesh.nodes[1].lower
    hi = mesh.nodes[1].upper
    # Send the loader's accepted triangles once, without embedding vertex data in the case spec.
    vertices = Float32.(reinterpret(Float64, mesh.faces))
    all(isfinite, vertices) || throw(ArgumentError("STL coordinates exceed the preview range"))
    triangles = Base64.base64encode(reinterpret(UInt8, htol.(reinterpret(UInt32, vertices))))
    return Dict{String, Any}(
        "path" => stl_path,
        "trianglesF32LE" => triangles,
        "filename" => isempty(filename) ? basename(stl_path) : basename(filename),
        "triangleCount" => length(mesh.faces),
        "bounds" => Dict{String, Any}(
            "min" => Float64[lo[1], lo[2], lo[3]],
            "max" => Float64[hi[1], hi[2], hi[3]],
        ),
        "closed" => closed,
        "warning" => warning_msg,
    )
end

function handle_builder_request!(v, method::AbstractString, target::AbstractString,
                                 headers::AbstractDict, body::AbstractVector{UInt8}, sock)::Bool
    path_only = first(split(String(target), '?'))
    startswith(path_only, "/api/builder/") || return false

    if method == "OPTIONS"
        _send_http(sock, "204 No Content", "text/plain; charset=utf-8", "")
        return true
    end

    try
        if path_only == "/api/builder/templates" && method == "GET"
            _send_http(sock, "200 OK", "application/json; charset=utf-8", _templates_json())
        elseif path_only == "/api/builder/cases" && method == "GET"
            _send_json(sock, "200 OK", Dict{String, Any}("cases" => _saved_cases()))
        elseif path_only == "/api/builder/cases/save" && method == "POST"
            payload = _parse_body_dict(body)
            spec = get(payload, "spec", payload)
            spec isa AbstractDict || throw(ArgumentError("Expected JSON object with 'spec'"))
            cname = _get_str(payload, "name", "")
            _send_json(sock, "200 OK", _save_builder_case!(spec; name = cname))
        elseif path_only == "/api/builder/cases/open" && method == "POST"
            payload = _parse_body_dict(body)
            _send_json(sock, "200 OK", _open_builder_case(_get_str(payload, "id", "")))
        elseif path_only == "/api/builder/cases" && method == "DELETE"
            get(headers, "x-builder-delete", "") == "1" || throw(ArgumentError("Missing builder delete header"))
            payload = _parse_body_dict(body)
            _send_json(sock, "200 OK", _delete_builder_case!(_get_str(payload, "id", "")))
        elseif path_only == "/api/builder/validation_refs" && method == "GET"
            _send_json(sock, "200 OK", Dict{String, Any}("refs" => _validation_ref_catalog()))
        elseif path_only == "/api/builder/validation_ref" && method == "GET"
            qstr = occursin('?', String(target)) ? last(split(String(target), '?'; limit = 2)) : ""
            ref_id = ""
            for kv in split(qstr, '&')
                if startswith(kv, "id=")
                    pm = parentmodule(@__MODULE__)
                    raw_id = kv[4:end]
                    ref_id = isdefined(pm, :_url_decode) ? pm._url_decode(raw_id) : raw_id
                    break
                end
            end
            _send_json(sock, "200 OK", _load_validation_ref(ref_id))
        elseif path_only == "/api/builder/setup" && method == "GET"
            # Require a same-origin request for case data including local paths.
            if get(headers, "x-builder-restore", "") != "1"
                _send_json(sock, "403 Forbidden", Dict("error" => "Missing builder restore header"))
            else
                setup = lock(v.msg_lock) do
                    v.builder_setup_json
                end
                _send_http(sock, "200 OK", "application/json; charset=utf-8", something(setup, "null"))
            end
        elseif path_only == "/api/builder/status" && method == "GET"
            _send_json(sock, "200 OK", builder_run_status())
        elseif path_only == "/api/builder/cancel" && method == "POST"
            payload = _parse_body_dict(body)
            _send_json(sock, "200 OK", cancel_builder_case!(v, get(payload, "runId", nothing)))
        elseif path_only == "/api/builder/motion_preview" && method == "POST"
            _send_json(sock, "200 OK", _motion_preview(_parse_body_dict(body)))
        elseif path_only == "/api/builder/paddle" && method == "POST"
            _send_json(sock, "200 OK", _paddle_preview(_parse_body_dict(body)))
        elseif path_only == "/api/builder/discretize" && method == "POST"
            spec = _parse_body_dict(body)
            result = discretize_builder_case(spec)
            _send_json(sock, "200 OK", result)
        elseif path_only == "/api/builder/upload_stl" && method == "POST"
            payload = _parse_body_dict(body)
            result = _handle_upload_stl(payload)
            _send_json(sock, "200 OK", result)
        elseif path_only == "/api/builder/export_script" && method == "POST"
            spec = _parse_body_dict(body)
            script = generate_case_script(spec)
            sim_name = _sanitize_ident(_get_str(spec, "simulationName", "CustomSPHCase"), "CustomSPHCase")
            _send_json(sock, "200 OK", Dict{String, Any}(
                "filename" => "$(sim_name).jl",
                "script" => script,
            ))
        elseif path_only == "/api/builder/sweeps" && method == "GET"
            _send_json(sock, "200 OK", _saved_sweeps())
        elseif path_only == "/api/builder/sweeps" && method == "DELETE"
            get(headers, "x-builder-delete", "") == "1" || throw(ArgumentError("Missing builder delete header"))
            _delete_saved_sweep!(v, get(_parse_body_dict(body), "folder", ""))
            _send_json(sock, "200 OK", Dict("deleted" => true))
        elseif path_only == "/api/builder/sweeps" && method == "POST"
            payload = _parse_body_dict(body)
            _send_json(sock, "200 OK", _open_saved_sweep(v, get(payload, "folder", "")))
        elseif path_only == "/api/builder/run" && method == "POST"
            spec = _parse_body_dict(body)
            res = run_builder_case!(v, spec)
            _send_json(sock, "200 OK", res)
        elseif path_only == "/api/builder/run_batch" && method == "POST"
            payload = _parse_body_dict(body)
            cases = get(payload, "cases", nothing)
            cases isa AbstractVector || throw(ArgumentError("Expected 'cases' array (1 to $(MAX_BUILDER_ISPH_BATCH) cases)."))
            res = run_builder_batch!(v, cases)
            _send_json(sock, "200 OK", res)
        elseif path_only == "/api/builder/tune" && method == "POST"
            payload = _parse_body_dict(body)
            spec = get(payload, "spec", payload)
            spec isa AbstractDict || throw(ArgumentError("Expected JSON object with 'spec'"))
            mode_str = _get_str(payload, "mode", "speed")
            enforce_budget = _get_bool(payload, "enforceTimeBudget", true)
            max_sec = clamp(_get_f64(payload, "maxSeconds", 10.0), 2.0, 600.0)
            objs = _build_simulation_objects(spec)
            root = _sph_root()
            tune_res = root.TunerModule.auto_tune(
                objs.sim_geometries,
                objs.sim_meta,
                objs.sim_constants,
                objs.sim_kernel,
                objs.sim_visc,
                objs.sim_dd,
                objs.sim_ts;
                mode = mode_str,
                enforce_time_budget = enforce_budget,
                max_seconds = max_sec,
                SimMotion = objs.sim_motion,
                SimRigidBodyDynamics = objs.sim_rigid,
                SimDamping = objs.sim_damping,
            )
            _send_json(sock, "200 OK", root.TunerModule.tune_result_to_dict(tune_res))
        else
            _send_json(sock, "404 Not Found", Dict{String, Any}(
                "error" => "Unknown builder route: $(method) $(path_only)",
            ))
        end
    catch err
        msg = sprint(showerror, err)
        status = err isa ArgumentError ? "400 Bad Request" : "500 Internal Server Error"
        _send_json(sock, status, Dict{String, Any}("error" => msg))
    end
    return true
end
