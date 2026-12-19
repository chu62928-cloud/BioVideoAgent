import hashlib
import json
import logging
import os
from pathlib import Path
from dataclasses import dataclass, field

from ..evolution.primitive_module import read_primitive_metadata
from .visual_limits import HOST_VISUAL_METADATA, legacy_visual_limits, validate_visual_limits, visual_limits
from ..evolution.evolved_runtime import DEFAULT_PRIMITIVES, bind_primitive
from typing import Callable

from ..rendering.plugins.flow_chain import ALLOWED_FIELDS as FLOW_FIELDS, FLOW_PROMPT, compile_flow, validate_flow
from ..review.flow_audit import audit_flow
from ..rendering.plugins import hinge_valve_aperture, spatial_gradient, natural_motion


VISUAL_CAPABILITIES = frozenset({
    "directed_relation", "external_observation", "aperture_change", "continuous_track",
    "local_opening", "particle_redistribution", "selective_transport", "particle_adhesion",
    "contact_transfer", "template_guided_growth", "independent_stage_control",
    "independent_attachment", "full_span_separation", "antiparallel_segmented_growth",
})


@dataclass(frozen=True)
class ArchetypePlugin:
    name: str
    capability_summary: str
    ir_prompt: str
    validate: Callable
    compile: Callable
    audit_l0: Callable
    visual_conventions: str = ""
    example_specs: dict[str,dict] = field(default_factory=dict)
    allowed_fields: frozenset[str] | None = None
    fixed_layout: bool = False
    source_sha256: str | None = None
    capabilities: frozenset[str] = field(default_factory=frozenset)
    visual_limits: dict = field(default_factory=legacy_visual_limits)

    planning_intent: type | None = None

    def draft_schema(self):
        if self.source_sha256 is None:
            return None
        example = {key: value for key, value in self.example_specs["default"].items() if key != "archetype"}
        fields = (self.allowed_fields or frozenset()) | example.keys()
        return {
            "allowed_top_level_keys": sorted(fields - {"archetype"}),
            "example_spec_json": json.dumps(example, ensure_ascii=False, separators=(",", ":")),
        }


def gradient_example(mode):
    exchange = mode=="equilibrium_exchange"
    return dict(archetype="spatial_gradient",field_mode=mode,
                regions=[dict(id=k,label=k.title(),side=k,tint_color="#28394A") for k in ("left","right")],
                barrier=dict(id="divider",label="Continuous medium",style="none"),
                species=[dict(id="mobile",label="Particles",shape="circle",color="#F3A452",permeant=True,
                              initial_counts=dict(left=8 if exchange else 12,right=8 if exchange else 4),
                              final_counts=dict(left=8,right=8))],
                label_events=[dict(target_id=k,text=label,start_frac=0) for k,label in (("mobile","Particles"),("left","Left region"),("right","Right region"))],
                phases=[dict(id="motion",start_frac=0,end_frac=1,active_species_ids=["mobile"],
                             process="dynamic_equilibrium" if exchange else "diffuse",
                             net_flux_direction="balanced_zero" if exchange else "left_to_right")])


def aperture_example(mode, reference, moving, *auxiliary, flow_cue=None):
    structures = [
        dict(id=key, label=label, color=color)
        for key, label, color in (reference, moving)
    ]
    return dict(
        archetype=hinge_valve_aperture.NAME, mechanism_mode=mode, initial_value=0,
        reference_structure=structures[0], moving_structure=structures[1],
        auxiliary_structures=list(auxiliary),
        transitions=[dict(id="open",start_frac=.1,end_frac=.5,to_value=1)],
        flow_cue=flow_cue,
        label_events=[dict(target_id=obj["id"],text=obj["label"],start_frac=0)
                      for obj in [*structures,*auxiliary]],
    )


class ArchetypeRegistry:
    def __init__(self, include_staging=None, *, primitive_dir=None):
        self.plugins = {}
        self.staging_names = set()
        flow=dict(archetype="flow_chain",nodes=[dict(id=k,entity_name=k,role_label="",visual_kind="symbol")
                                               for k in ("source","target")],
                  edges=[{"from":"source","to":"target","edge_type":"energy","start_frac":0,
                          "end_frac":1,"initial_state":"visible"}],node_events=[])
        cover=dict(archetype="hinge_valve_aperture",mechanism_mode="curtain_cover",initial_value=0,
                   reference_structure=dict(id="base",label="Reference",color="#408FD0"),
                   moving_structure=dict(id="cover",label="Cover",color="#F29372"),
                   auxiliary_structures=[],transitions=[dict(id="close",start_frac=0,end_frac=1,to_value=1)])
        pore = aperture_example("paired_pore",
                                ("tissue","Surrounding tissue","#3E7D4C"),
                                ("cells","Paired cells","#5DBB63"),
                                dict(id="stimulus",label="Opening cue",color="#E4572E",role="stimulus",side="top"))
        valve = aperture_example("hinged_valve",
                                 ("wall","Channel walls","#408FD0"),
                                 ("leaflets","Valve leaflets","#F29372"),
                                 dict(id="pressure",label="Pressure difference",color="#8669BF",role="context",side="top"),
                                 dict(id="flow",label="Forward flow",color="#D1558A",role="context",side="left"),
                                 flow_cue=dict(start_frac=.55,end_frac=1,direction="forward"))
        examples={hinge_valve_aperture.NAME:{"curtain_cover":cover,"paired_pore":pore,"hinged_valve":valve},spatial_gradient.NAME:{
            mode:gradient_example(mode) for mode in ("selective_membrane","equilibrium_exchange")}}
        self.register(ArchetypePlugin("flow_chain", "Visible-contour anchors are solved automatically at compile time. Rigid subjects, directed energy, matter, signal or inhibition, hidden/dim edges and timed role labels.",
                                      FLOW_PROMPT, validate_flow, compile_flow, audit_flow,
                                      "Rigid silhouettes identify subjects in any pose. Edges of one semantic type share a color. Visible inherited edges are complete at opening; a moving highlight shows forward transmission except on inhibition edges.",{"inherited":flow}, FLOW_FIELDS, fixed_layout=True,
                                      capabilities=frozenset({"directed_relation"}),
                                      visual_limits=visual_limits(5, 5, 5, extras=True, arrows=True, grammar=[
                                          "Use rigid nodes connected by directed edges. Animate transfers using the edge vocabulary."
                                      ])))

        self.register(ArchetypePlugin(natural_motion.NAME,"One observable natural movement with an independently reviewed opening frame.",
            natural_motion.PROMPT,natural_motion.validate,natural_motion.compile_ir,natural_motion.audit,
            natural_motion.NATURAL_CONTEXT+" "+natural_motion.LOCKED_CAMERA,{"single_movement":natural_motion.EXAMPLE}, natural_motion.ALLOWED_FIELDS,
            capabilities=frozenset({"external_observation"}),
            visual_limits=visual_limits(0, 0, 0, translation=True, grammar=[
                "Plan one externally observable movement in natural footage. Omit programmatic labels, arrows and overlays."
            ])))
        conventions = {
            hinge_valve_aperture.NAME: hinge_valve_aperture.APERTURE_LIMITS + " Textbook 2D cross-sections only. Preserve mechanism_mode across adjacent shots. Every peripheral dot has a label. For curtain_cover the curtain canvas has two main layers: a fixed central reference circle and a curved cover. Up to three peripheral indicator dots are supported. Plan and assess these layers; an additional nested anatomical background is outside this canvas. At value=0 the cover retains a visible rim 8-10% of the reference height, attached to the top; its leader stays attached. Radial apertures stay concentric; paired pores and paired valve leaflets remain symmetric about the fixed reference.",
            spatial_gradient.NAME: spatial_gradient.MODE_GUIDE + " Fixed regions and barriers show particle redistribution. Use this view to explain transport; structural collapse or moving cell outlines require a separate capability.",
        }
        abilities = {
            hinge_valve_aperture.NAME: {"aperture_change"},
            spatial_gradient.NAME: {"particle_redistribution", "selective_transport"},
        }
        limits = {
            hinge_valve_aperture.NAME: visual_limits(4, 1, 5, grammar=[
                conventions[hinge_valve_aperture.NAME],
                "Use geometric aperture or cover movement and supported peripheral cues. Do not add a diagram arrow."
            ]),
            spatial_gradient.NAME: visual_limits(3, 2, 5, arrows=True, grammar=[
                conventions[spatial_gradient.NAME],
                "Label both fixed compartments and all species. Use an optional barrier and a net-flow arrow only when appropriate to the phase."
            ]),
        }
        for module, summary in (
            (hinge_valve_aperture, "2D geometric gating mechanisms only. External skin and hair deformation require natural observation. curtain_cover extends a curved cover down from a persistent upper rim and retracts it over a fixed dome. It does not rotate in 3D. radial_aperture scales a concentric opening in a fixed outer ring. paired_pore opens a central gap between symmetric curved sides. hinged_valve rotates one pair of leaflets inside one straight two-wall channel. Three visible tracers pass through the open gate or reverse above the closed gate. Plan one gate, one pair of walls, and one flow direction per shot."),
            (spatial_gradient, spatial_gradient.MODE_GUIDE),
        ):
            self.register(ArchetypePlugin(module.NAME, summary, module.PROMPT, module.validate, module.compile_ir, module.audit, conventions[module.NAME],examples[module.NAME], module.ALLOWED_FIELDS, fixed_layout=True,
                                          capabilities=frozenset(abilities[module.NAME]), visual_limits=limits[module.NAME],
                                          planning_intent=module.INTENT))

        self._load_evolved(Path(primitive_dir) if primitive_dir is not None else DEFAULT_PRIMITIVES,
                           os.getenv("BIOVIDEO_INCLUDE_STAGING") == "1" if include_staging is None else include_staging)

    def _load_evolved(self, directory, include_staging):
        manifest = directory / "registry_manifest.json"
        if not manifest.exists():
            return
        logger = logging.getLogger(__name__)
        try:
            if manifest.is_symlink():
                raise ValueError("Registry manifest cannot be a symlink")
            entries = json.loads(manifest.read_text(encoding="utf-8"))
            if entries["version"] != 1 or not isinstance(entries["primitives"], list):
                raise ValueError("Invalid registry manifest")
        except (ValueError, KeyError, TypeError, OSError) as exc:
            logger.warning("Evolved primitive registry refused: %s",exc)
            return
        registered = set()
        for entry in entries["primitives"]:
            if not isinstance(entry,dict):
                logger.warning("Invalid primitive registry entry")
                continue
            name = entry.get("name")
            if isinstance(name,str) and entry.get("module_file") == name + ".py":
                registered.add(name + ".py")
            if entry.get("status") != "core" and not (include_staging and entry.get("status") == "staging"):
                continue
            try:
                if not isinstance(name,str) or entry.get("module_file") != name + ".py" or Path(name).name != name:
                    raise ValueError("Invalid module filename")
                path = directory / entry["module_file"]
                if path.is_symlink() or not path.is_file() or path.stat().st_size > 65_536:
                    raise ValueError("Invalid plugin file")
                source = path.read_bytes()
                if hashlib.sha256(source).hexdigest() != entry.get("sha256"):
                    raise ValueError("SHA-256 integrity mismatch")
                metadata = read_primitive_metadata(source.decode("utf-8"),entry.get("banned_topic_tokens",[]))
                if metadata["NAME"] != name:
                    raise ValueError("Registered name differs from plugin NAME")
                if "visual_limits" in entry:
                    limits = validate_visual_limits(entry["visual_limits"])
                    declared = metadata.get("VISUAL_LIMITS")
                    if declared is not None:
                        # Host observations can supplement fields absent from a frozen module.
                        additions = HOST_VISUAL_METADATA - declared.keys()
                        comparable = {key:value for key,value in limits.items() if key not in additions}
                        if declared != comparable:
                            raise ValueError("Registry visual_limits differ from the hashed module declaration")
                    metadata["VISUAL_LIMITS"] = limits
                self.register(bind_primitive(source,metadata))
                if entry["status"] == "staging":
                    self.staging_names.add(name)
            except (ValueError, SyntaxError, TypeError, OSError) as exc:
                logger.warning("Evolved primitive %s refused: %s",name,exc)
        for path in directory.glob("*.py"):
            if path.name not in registered:
                logger.warning("Unregistered primitive file refused: %s",path.name)

    def compiled_plugins(self):
        return self.plugin_names() - {natural_motion.NAME}

    def plugin_names(self):
        return set(self.plugins)

    def core_plugin_names(self):
        return self.plugin_names() - self.staging_names

    def register(self, plugin):
        if plugin.name in self.plugins:
            raise ValueError(f"Duplicate archetype {plugin.name}")
        self.plugins[plugin.name] = plugin

    def compatible_plugins(self, required, eligible=None):
        return {name for name, plugin in self.plugins.items()
                if (eligible is None or name in eligible) and required <= plugin.capabilities}

    def capability_manifest(self):
        return {p.name: {"summary": p.capability_summary, "ir_prompt": p.ir_prompt, "visual_conventions":p.visual_conventions,"example_specs":p.example_specs,
                         "capabilities":sorted(p.capabilities),"visual_limits":p.visual_limits,
                         **({"planning_intent": p.planning_intent.view()} if p.planning_intent else {})}
                for p in self.plugins.values()}
