"""Trusted Manim scene. Input is compiler-generated JSON in sandbox coordinates."""
import json
from pathlib import Path

import numpy as np
from manim import (AnimationGroup, Arrow, GrowArrow, Circle, Dot, FadeIn, FadeOut, Group,
                   SVGMobject, Line, Scene, Succession, Text, VGroup, Wait, linear)


def point(xy):
    return np.array([(xy[0]-640)/90,(360-xy[1])/90,0.])


class Lesson(Scene):
    def construct(self):
        graph = json.loads(Path("object_registry.json").read_text())
        duration = graph["duration"]
        tracks = []
        def track(start, animation):
            if start > 0:
                animation = Succession(Wait(start*duration),animation,group=Group())
            tracks.append(animation)

        for obj in graph["objects"]:
            if obj["role"] == "subject":
                if obj["asset"]:
                    shape = SVGMobject(obj["asset"],fill_color=obj["color"],fill_opacity=1,stroke_width=0).scale_to_fit_width(obj["width"]/90)
                else:
                    shape = Circle(radius=min(obj["width"],obj["height"])/180,color=obj["color"],fill_opacity=.6)
            else:
                lines = [Text(line,font="DejaVu Sans",font_size=obj["size"]) for line in obj["lines"]]
                shape = VGroup(*lines).arrange(np.array([0.,-1.,0.]),buff=.23)
                left,top,right,bottom = obj["box"]
                shape.scale(min((right-left-4)/90/shape.width,(bottom-top)/90/shape.height))
            shape.move_to(point(obj["center"]))
            start = obj.get("start",0)
            if start:
                track(start,FadeIn(shape,run_time=min(.18,(1-start)*duration)))
            else:
                self.add(shape)
        for event in graph["events"]:
            kind = event["kind"]
            if kind == "label":
                continue
            a,b = point(event["begin"]),point(event["end"])
            seconds = (event["stop"]-event["start"])*duration
            colors = dict(energy="#FFD34D",matter="#7EE6BA",signal="#77CDFF",inhibition="#F89C99")
            if kind == "inhibition":
                perp = np.array([a[1]-b[1],b[0]-a[0],0.])
                perp *= .14/np.linalg.norm(perp)
                edge = VGroup(Line(a,b),Line(b-perp,b+perp)).set_color(colors[kind])
            else:
                edge = Arrow(a,b,buff=0,color=colors[kind],stroke_width=4,max_tip_length_to_length_ratio=.16)
            if event.get("initial_state") == "dim":
                self.add(edge.copy().set_opacity(.3))
            count = 3 if kind == "matter" else 1
            reveal = (FadeIn(edge,run_time=seconds) if kind=="inhibition" else GrowArrow(edge,run_time=seconds/count,rate_func=linear))
            if event.get("initial_state") == "visible":
                self.add(edge)
                if kind == "inhibition":
                    pulse = edge.animate(rate_func=lambda t: np.sin(np.pi*t),run_time=seconds).set_opacity(.45)
                    track(event["start"],pulse)
            else:
                track(event["start"],reveal)
            if kind != "inhibition":
                for i in range(count):
                    marker = (Circle(radius=.12,stroke_width=4,color="#EF58EF") if kind=="signal"
                              else Dot(radius=.085,color="#EF58EF"))
                    if event.get("initial_state") == "visible":
                        direction = (b-a)/np.linalg.norm(b-a)
                        half = min(.15,np.linalg.norm(b-a)/5)
                        marker = VGroup(Line(-half*direction,half*direction,color="#FFFFFF",stroke_width=7),
                                        Dot(radius=.14,color="#EF58EF"),Dot(radius=.055,color="#FFFFFF"))
                    marker.move_to(a)
                    travel = seconds/count
                    motion = Succession(FadeIn(marker,run_time=travel*.04),marker.animate(rate_func=linear,run_time=travel*.92).move_to(b),
                                        FadeOut(marker,run_time=travel*.04),group=Group())
                    track(event["start"]+(event["stop"]-event["start"])*i/count,motion)
        self.play(AnimationGroup(Wait(duration),*tracks,lag_ratio=0))
