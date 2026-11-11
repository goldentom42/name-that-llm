"""Append GPU/CPU/RAM/board readings to a CSV every few seconds, fsync'd so they survive a hard reset.

    python src/sensor_log.py logs/sensors.csv 5      (runs until killed)

Board readings (ASUS PRIME X299-A, nct6796 chip) need `sudo modprobe nct6775` once per boot; without it those columns are empty.
CPU package power is not logged: this machine's RAPL counter reports about 1 W under load, which is not credible.
The 12 V and 5 V lines are read through dividers: x12 and x5 is the usual ASUS scaling (assumed, gives 11.9 V and 4.96 V).
"""
import os, subprocess, sys, time

out, every = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 5
q = 'power.draw,temperature.gpu,utilization.gpu,clocks.sm,memory.used,fan.speed,clocks_event_reasons.active'
# column -> (file in the nct hwmon dir, scale)
BOARD = {'vcore': ('in0_input', 1e-3), 'v12': ('in4_input', 12e-3), 'v5': ('in1_input', 5e-3), 'v3_3': ('in3_input', 1e-3),
         'systin_c': ('temp1_input', 1e-3), 'cputin_c': ('temp2_input', 1e-3), 'auxtin2_c': ('temp5_input', 1e-3),
         'fan1_rpm': ('fan1_input', 1), 'fan2_rpm': ('fan2_input', 1)}


def hwmon(name_prefix):
    for h in os.listdir('/sys/class/hwmon'):
        d = f'/sys/class/hwmon/{h}'
        if open(f'{d}/name').read().strip().startswith(name_prefix): return d
    return None


def cpu_package_temp():
    d = hwmon('coretemp')
    return int(open(f'{d}/temp1_input').read()) / 1000 if d else float('nan')


def board():
    d = hwmon('nct')
    vals = []
    for f, s in BOARD.values():
        try: v = int(open(f"{d}/{f}").read()) * s; vals.append(str(v) if s == 1 else f'{v:.3g}')
        except Exception: vals.append('')
    return ','.join(vals)


def ram_used_gib():
    m = dict(l.split(':') for l in open('/proc/meminfo'))
    kb = lambda k: int(m[k].split()[0])
    return (kb('MemTotal') - kb('MemAvailable')) / 2**20


with open(out, 'a') as f:
    if f.tell() == 0: f.write('time,gpu_w,gpu_c,gpu_util,gpu_mhz,gpu_mem_mib,fan,throttle,cpu_c,load1,ram_gib,' + ','.join(BOARD) + '\n')
    while True:
        try:
            g = subprocess.run(['nvidia-smi', f'--query-gpu={q}', '--format=csv,noheader,nounits'],
                               capture_output=True, text=True, timeout=10).stdout.strip().replace(', ', ',')
        except Exception as e:
            g = f'err {e}'.replace(',', ';')
        f.write(f'{time.strftime("%H:%M:%S")},{g},{cpu_package_temp():.0f},{os.getloadavg()[0]:.1f},{ram_used_gib():.1f},{board()}\n')
        f.flush(); os.fsync(f.fileno()); time.sleep(every)
