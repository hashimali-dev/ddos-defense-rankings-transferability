# writes a small synthetic classic pcap (Ethernet/IPv4) from the lab generator, for testing ext_validation.py
import struct, numpy as np, ddos_lab as L
L.BASE_PPS = 150
rng = np.random.default_rng(1); g = L.Gen(rng)
out = open('test_bg.pcap', 'wb'); out.write(struct.pack('<IHHiIII', 0xa1b2c3d4, 2, 4, 0, 0, 65535, 1))
for t in range(1500):
    s, p, z, sy, ud = g.legit(t)
    for i in range(len(s)):
        ip = 0x0A000000 | int(s[i] % 16777216)
        proto = 17 if ud[i] else 6
        l4 = struct.pack('>HHIIBBHHH', 40000, int(p[i]), 0, 0, 0x50, 0x02 if sy[i] else 0x10, 0, 0, 0) if proto == 6 else struct.pack('>HHHH', 40000, int(p[i]), 8, 0)
        iph = struct.pack('>BBHHHBBHII', 0x45, 0, 20 + len(l4), 0, 0, 64, proto, 0, ip, 0xC0A80001)
        pkt = b'\0' * 12 + b'\x08\x00' + iph + l4
        out.write(struct.pack('<IIII', t, int(rng.integers(0, 10**6)), len(pkt), int(z[i]))); out.write(pkt)
out.close()
