"""One place that maps --method to its class, used by main.py and tests/smoke_run.py so
the two never drift apart on how a method is constructed."""


def build_method(args):
    if args.method == "MultiFCL":
        from methods_clip.MultiFCL import MultiFCL

        return MultiFCL(args)
    if args.method == "GossipMultiFCL":
        from methods_clip.GossipMultiFCL import GossipMultiFCL

        return GossipMultiFCL(args)
    raise ValueError(f"Unknown --method {args.method!r}")
