//! Reads one night as JSON on stdin:
//!   {"events": [[tag, unix_ms, "body_hex"], ...], "bedtime": [start_ms, end_ms],
//!    "scalars": [age, bmi, sex]}  (bmi -1 / sex -1 = unknown; sex 2 male, 1 female)
//! Uses tags 0x72 (sleep_acm_period, 30 s motion stats), 0x60 (ibi_and_amplitude),
//! 0x75 (sleep_temp). Writes {"timestamps_ms": [...], "stages": [1..4], "probs": [[deep, light, rem, wake]]}
//! with labels 1 deep, 2 light, 3 REM, 4 wake. Exit 2 with {"error": ...} if staging is rejected.
use oura_analysis::ported::sleepstaging::pipeline::{correct_beats, stage_night_default, Inputs};
use oura_protocol::events::decode_event_body;
use serde_json::{json, Value};
use std::io::Read;

fn main() {
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s).expect("stdin");
    let v: Value = serde_json::from_str(&s).expect("json");
    let bt = v["bedtime"].as_array().expect("bedtime");
    let bedtime = [bt[0].as_i64().unwrap(), bt[1].as_i64().unwrap()];
    let sc = v["scalars"].as_array().cloned().unwrap_or_default();
    let scal = |i: usize, d: f32| sc.get(i).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(d);
    let scalars = [scal(0, 40.0), scal(1, -1.0), scal(2, -1.0)];

    let mut acm: Vec<(i64, [f32; 6])> = vec![];
    let mut beats: Vec<(u64, u16, u16)> = vec![];
    let mut temp: Vec<(i64, f32)> = vec![];
    for e in v["events"].as_array().expect("events") {
        let tag = e[0].as_u64().unwrap() as u8;
        let ts = e[1].as_i64().unwrap();
        let body = match hex::decode(e[2].as_str().unwrap_or("")) { Ok(b) => b, Err(_) => continue };
        let Some(d) = decode_event_body(tag, &body) else { continue };
        match tag {
            // Assembly mirrors open_oura sleepstaging/events.rs::collect.
            0x72 => {
                let m: Vec<f32> = d["acm_mad"].as_array().map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect()).unwrap_or_default();
                if m.len() >= 6 && bedtime[0] <= ts && ts <= bedtime[1] {
                    acm.push((ts, [m[5], m[4], m[3], m[2], m[1], m[0]]));
                }
            }
            0x60 => {
                let ibis: Vec<i64> = d["ibi_ms"].as_array().map(|a| a.iter().map(|x| x.as_i64().unwrap_or(0)).collect()).unwrap_or_default();
                let amps: Vec<i64> = d["amplitude"].as_array().map(|a| a.iter().map(|x| x.as_i64().unwrap_or(0)).collect()).unwrap_or_default();
                for i in 0..ibis.len() {
                    let bt = ts - ibis[i..].iter().sum::<i64>();
                    if bedtime[0] <= bt && bt <= bedtime[1] {
                        beats.push((bt as u64, ibis[i].clamp(0, 65535) as u16, amps.get(i).copied().unwrap_or(0).clamp(0, 65535) as u16));
                    }
                }
            }
            0x75 => {
                if let Some(t) = d["temps_c"].as_array().filter(|a| !a.is_empty()) {
                    let n = t.len() as i64;
                    for (i, x) in t.iter().enumerate() {
                        let tt = ts - 30_000 * (n - 1 - i as i64);
                        if bedtime[0] <= tt && tt <= bedtime[1] { temp.push((tt, x.as_f64().unwrap_or(0.0) as f32)); }
                    }
                }
            }
            _ => {}
        }
    }
    // events arrive in ring order; the beat corrector is stateful, so beats keep stream order
    acm.sort_by(|a, b| a.0.cmp(&b.0));
    temp.sort_by(|a, b| a.0.cmp(&b.0));
    let (ibi_ts, ibi_vals) = correct_beats(&beats);
    let acm_ts: Vec<i64> = acm.iter().map(|x| x.0).collect();
    let acm_vals: Vec<[f32; 6]> = acm.iter().map(|x| x.1).collect();
    let t_ts: Vec<i64> = temp.iter().map(|x| x.0).collect();
    let t_vals: Vec<f32> = temp.iter().map(|x| x.1).collect();
    let inp = Inputs {
        acm_values: &acm_vals, acm_timestamps: &acm_ts,
        ibi_values: &ibi_vals, ibi_timestamps: &ibi_ts,
        temp_values: &t_vals, temp_timestamps: &t_ts,
        scalars, bedtime,
    };
    match stage_night_default(&inp, true, true) {
        Ok(out) => {
            let n = out.timestamps_ms.len();
            let mut stages = Vec::with_capacity(n);
            let mut probs = Vec::with_capacity(n);
            for i in 0..n {
                stages.push(out.stages.at(i, 0).round() as i64);
                probs.push([out.stages.at(i, 1), out.stages.at(i, 2), out.stages.at(i, 3), out.stages.at(i, 4)]);
            }
            println!("{}", json!({"timestamps_ms": out.timestamps_ms, "stages": stages, "probs": probs,
                "n_acm": acm_vals.len(), "n_beats": ibi_vals.len(), "n_temp": t_vals.len()}));
        }
        Err(e) => {
            println!("{}", json!({"error": format!("{e:?}"), "n_acm": acm_vals.len(), "n_beats": beats.len(), "n_temp": t_vals.len()}));
            std::process::exit(2);
        }
    }
}
