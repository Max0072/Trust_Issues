"""Customer devices (DeviceLink): phones, browsers, devices shared by families and by mule herders."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from datalab.synth.core import DAY, HOUR, random_ids, stream
from datalab.synth.population import World

MOBILE, WEB = 0, 1


@dataclass
class Devices:
    dev_id: list[str] = field(default_factory=list)
    platform: list[str] = field(default_factory=list)
    sdk: list[bool] = field(default_factory=list)
    # DeviceLink rows: (device, customer, first_seen, trusted, ip)
    link_dev: list[int] = field(default_factory=list)
    link_cust: list[int] = field(default_factory=list)
    link_seen: list[int] = field(default_factory=list)
    link_trusted: list[bool] = field(default_factory=list)
    link_ip: list[str] = field(default_factory=list)
    # timeline of a customer's devices by kind: cust -> kind -> [(first_seen, dev)]
    timeline: dict[int, dict[int, list[tuple[int, int]]]] = field(default_factory=dict)
    cust_ip: dict[int, str] = field(default_factory=dict)
    _ids: list[str] = field(default_factory=list)
    _taken: set[str] = field(default_factory=set)

    def new_device(self, rng: np.random.Generator, platform: str, sdk: bool, dev_id: str | None = None) -> int:
        if dev_id is None:
            dev_id = random_ids(rng, "dev_", 1, self._taken)[0]
        else:
            self._taken.add(dev_id)
        self.dev_id.append(dev_id)
        self.platform.append(platform)
        self.sdk.append(sdk)
        return len(self.dev_id) - 1

    def link(self, dev: int, cust: int, seen: int, trusted: bool, ip: str, kind: int | None, timeline: bool = True,
             floor: int | None = None) -> None:
        if floor is not None:
            seen = max(int(seen), int(floor))
        self.link_dev.append(dev)
        self.link_cust.append(cust)
        self.link_seen.append(int(seen))
        self.link_trusted.append(trusted)
        self.link_ip.append(ip)
        if timeline and kind is not None:
            self.timeline.setdefault(cust, {}).setdefault(kind, []).append((int(seen), dev))

    def device_at(self, cust: int, kind: int, t: int) -> int:
        """The latest device of the given kind that appeared no later than t (otherwise the very first one)."""
        tl = self.timeline.get(cust, {})
        lst = tl.get(kind) or tl.get(1 - kind)
        if not lst:
            return -1
        best = lst[0][1]
        for seen, dev in lst:
            if seen <= t:
                best = dev
        return best

    def has_kind(self, cust: int, kind: int) -> bool:
        return bool(self.timeline.get(cust, {}).get(kind))


def build_devices(w: World) -> Devices:
    rng = stream(w.seed, "devices")
    hp = w.params.honest
    pp = w.params.population
    sdk_share = w.params.sdk.app_sdk_share
    d = Devices()
    years = (w.t1 - w.t0) / (365 * DAY)
    ip_ids = random_ids(rng, "ip_", w.n)
    demo_dev = {"maria": ("dev_maria", "ANDROID"), "andreas": ("dev_andreas", "IOS"), "mule_student": ("dev_student_mule", "ANDROID")}
    for i in range(w.n):
        d.cust_ip[i] = ip_ids[i]
        if not w.digital[i]:
            continue
        first = int(min(w.digital_since_t[i], w.start_t[i]))
        if w.demo[i]:
            dev_id, plat = demo_dev[w.demo[i]]
            j = d.new_device(rng, plat, True, dev_id)
            d.link(j, i, first, True, ip_ids[i], MOBILE)
            continue
        if w.channel[i] != "WEB" or not w.web_user[i] or rng.random() < 0.7:
            plat = "ANDROID" if rng.random() < pp.android_share else "IOS"
            j = d.new_device(rng, plat, bool(rng.random() < sdk_share))
            d.link(j, i, first - int(rng.uniform(0, 200) * DAY) if first < w.t0 else first, True, ip_ids[i], MOBILE,
                   floor=int(w.since_t[i]))
            if rng.random() < hp.new_phone_per_year * years:
                t = int(w.start_t[i] + rng.random() * (w.t1 - w.start_t[i]))
                plat2 = plat if rng.random() < 0.8 else ("IOS" if plat == "ANDROID" else "ANDROID")
                j2 = d.new_device(rng, plat2, bool(rng.random() < sdk_share))
                d.link(j2, i, t, bool(rng.random() >= hp.new_device_untrusted_share), ip_ids[i], MOBILE)
        if w.web_user[i]:
            j = d.new_device(rng, "WEB", False)
            d.link(j, i, first - int(rng.uniform(0, 100) * DAY) if first < w.t0 else first, True, ip_ids[i], WEB,
                   floor=int(w.since_t[i]))
            k = rng.poisson(hp.new_web_fingerprint_per_year * years)
            for t in np.sort(w.start_t[i] + rng.random(k) * (w.t1 - w.start_t[i])):
                j = d.new_device(rng, "WEB", False)
                d.link(j, i, int(t), bool(rng.random() >= hp.new_device_untrusted_share), ip_ids[i], WEB)
    # shared family devices (tablet / PC): a second customer sees the same device
    pool = w.random_pool()
    pool = pool[w.digital[pool]]
    k = int(len(pool) * pp.household_shared_device_share / 2)
    if k:
        pairs = rng.choice(pool, (k, 2), replace=False)
        for a, b in pairs:
            j = d.new_device(rng, "WEB", False)
            seen = int(max(w.start_t[a], w.start_t[b]) - rng.uniform(0, 300) * DAY)
            seen = max(seen, int(max(w.since_t[a], w.since_t[b])))
            d.cust_ip[int(b)] = d.cust_ip[int(a)]
            d.link(j, int(a), seen, True, d.cust_ip[int(a)], WEB)
            d.link(j, int(b), seen, True, d.cust_ip[int(a)], WEB)
    return d


def add_case_device(d: Devices, rng: np.random.Generator, cust: int, t: int, android_share: float, sdk_share: float,
                    untrusted_share: float = 0.6) -> int:
    """A new device before a fraudulent payment (the victim reinstalled the app / installed it on a new phone)."""
    plat = "ANDROID" if rng.random() < android_share else "IOS"
    j = d.new_device(rng, plat, bool(rng.random() < sdk_share))
    seen = int(t - rng.uniform(0.1, 20) * HOUR)
    d.link(j, cust, seen, bool(rng.random() >= untrusted_share), d.cust_ip[cust], None, timeline=False)
    return j
