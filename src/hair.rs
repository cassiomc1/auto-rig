// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Convert ordered strand guides (or decoded HairDeck chains) into deform bones.
//! All coordinates are in the same rest space. No dependency on a particular DCC.
use crate::json::Json;
use crate::mathx::{parse_vec3, Vec3};

struct Curve {
    p: Vec<Vec3>,
    s: Vec<f32>,
    length: f32,
}

impl Curve {
    fn read(guide: &Json) -> Result<Self, String> {
        let points = guide
            .get("path")
            .or_else(|| guide.get("joints"))
            .unwrap_or(guide)
            .as_arr()
            .filter(|p| (2..=512).contains(&p.len()))
            .ok_or("expected 2..512 points per guide")?;
        let mut p: Vec<Vec3> = vec![];
        let mut s = vec![];
        let mut length = 0.;
        for point in points {
            let v = parse_vec3(point, "guide point")?;
            if let Some(&prev) = p.last() {
                let d = (v - prev).length();
                if d < 1e-6 {
                    continue;
                }
                length += d;
            }
            p.push(v);
            s.push(length);
        }
        if !length.is_finite() || length < 1e-5 {
            return Err("degenerate hair guide".into());
        }
        Ok(Self { p, s, length })
    }
    fn at(&self, t: f32) -> Vec3 {
        let a = t.clamp(0., 1.) * self.length;
        let i = self
            .s
            .partition_point(|&x| x < a)
            .clamp(1, self.p.len() - 1);
        self.p[i - 1].lerp(self.p[i], (a - self.s[i - 1]) / (self.s[i] - self.s[i - 1]))
    }
    fn difference(&self, other: &Self) -> f32 {
        [0., 0.5, 1.]
            .iter()
            .map(|&t| (self.at(t) - other.at(t)).length())
            .sum::<f32>()
            / (3. * self.length)
    }
}
fn vector(p: Vec3) -> Json {
    Json::Arr(
        p.to_array()
            .into_iter()
            .map(|x| Json::num(x.into()))
            .collect(),
    )
}

pub fn generate(input: &Json) -> Result<Json, String> {
    let parent = input
        .get("anchor_parent")
        .and_then(Json::as_str)
        .filter(|s| !s.trim().is_empty() && s.len() <= 192)
        .ok_or("expected anchor_parent")?;
    let guides = input
        .get("guides")
        .or_else(|| input.get("chains"))
        .and_then(Json::as_arr)
        .filter(|a| (1..=64).contains(&a.len()))
        .ok_or("expected 1..64 guides or chains")?;
    let predictions = match input.get("predictions") {
        None => vec![],
        Some(v) => v
            .as_arr()
            .filter(|a| a.len() <= 64)
            .ok_or("expected up to 64 predictions")?
            .iter()
            .map(Curve::read)
            .collect::<Result<Vec<_>, _>>()?,
    };
    let mut bones = vec![];
    let mut bindings = vec![];
    for (i, guide) in guides.iter().enumerate() {
        let line = Curve::read(guide)?;
        let best = predictions
            .iter()
            .enumerate()
            .map(|(j, p)| (j, line.difference(p)))
            .filter(|(_, d)| *d < 0.62)
            .min_by(|a, b| a.1.total_cmp(&b.1));
        let n = match guide.get("segments") {
            None => {
                if line.length > 0.35 {
                    4
                } else {
                    3
                }
            }
            Some(v) => v
                .as_f64()
                .filter(|n| (2.0..=8.0).contains(n) && n.fract() == 0.0)
                .ok_or("segments must be an integer in 2..8")? as usize,
        };
        let key = if guide.get("fringe").and_then(Json::as_bool) == Some(true) {
            "Franja"
        } else {
            "Hair"
        };
        let offset = bones.len();
        let mut anchor = parent.to_string();
        let pos = |j: usize| {
            let t = j as f32 / n as f32;
            let mut p = line.at(t);
            // Only use a nearby prediction for curvature. Keep the actual card's
            // root and tip, and bound the displacement by one segment's length.
            if let Some((k, dist)) = best {
                let delta = predictions[k].at(t) - p;
                let influence = 0.32 * (1. - dist / 0.62) * 4. * t * (1. - t);
                p = p + delta
                    * influence.min(0.24 * line.length / (n as f32 * delta.length().max(1e-7)));
            }
            p
        };
        for j in 0..n {
            let name = format!("{key}_{i:02}_{j:02}");
            let head = pos(j);
            let tail = pos(j + 1);
            if name == parent
                || !head.is_finite()
                || !tail.is_finite()
                || (head - tail).length() < 1e-6
            {
                return Err("invalid bone name or collapsed segment".into());
            }
            bones.push(Json::obj(vec![
                ("name".into(), Json::s(&name)),
                ("parent".into(), Json::s(&anchor)),
                ("head".into(), vector(head)),
                ("tail".into(), vector(tail)),
            ]));
            anchor = name;
        }
        let samples = match guide.get("samples") {
            None => line.s.iter().map(|s| s / line.length).collect::<Vec<_>>(),
            Some(v) => v
                .as_arr()
                .filter(|p| !p.is_empty() && p.len() <= 4096)
                .ok_or("expected 1..4096 samples")?
                .iter()
                .map(|v| {
                    v.as_f64()
                        .filter(|v| (0.0..=1.0).contains(v))
                        .map(|v| v as f32)
                        .ok_or("samples must be fractions")
                })
                .collect::<Result<Vec<_>, _>>()?,
        };
        let weights = samples
            .into_iter()
            .map(|t| {
                // Smooth overlapping influences. The first half-segment is pinned.
                let x = (t * n as f32 - 0.5).clamp(0., (n - 1) as f32);
                let a = x.floor() as usize;
                let u = f64::from(x.fract());
                let w = u * u * (3. - 2. * u);
                Json::Arr(vec![
                    Json::num((offset + a) as f64),
                    Json::num(1. - w),
                    Json::num((offset + (a + 1).min(n - 1)) as f64),
                    Json::num(w),
                ])
            })
            .collect();
        bindings.push(Json::obj(vec![
            ("weights".into(), Json::Arr(weights)),
            (
                "prediction".into(),
                best.map_or(Json::Null, |(k, _)| Json::num(k as f64)),
            ),
        ]));
    }
    Ok(Json::obj(vec![
        ("bones".into(), Json::Arr(bones)),
        ("bindings".into(), Json::Arr(bindings)),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::parse;
    #[test]
    fn roots_parentage_and_partition() {
        let input=parse(r#"{"anchor_parent":"Head","guides":[{"path":[[0,0,0],[0,0,0],[0,1,0]],"samples":[0,0.4,1]},{"joints":[[1,0,0],[1,1,0]],"fringe":true}],"predictions":[{"path":[[0,0,0],[0.2,0.5,0],[0,1,0]]}]}"#).unwrap();
        let result = generate(&input).unwrap();
        let bones = result.get("bones").unwrap().as_arr().unwrap();
        assert_eq!(bones.len(), 8);
        assert_eq!(bones[4].get("parent"), Some(&Json::s("Head")));
        assert_eq!(bones[5].get("parent"), bones[4].get("name"));
        assert_eq!(bones[0].get("head"), Some(&vector(Vec3::default())));
        assert_eq!(bones[3].get("tail"), Some(&vector(Vec3::new(0., 1., 0.))));
        let bindings = result.get("bindings").unwrap().as_arr().unwrap();
        assert_eq!(bindings[0].get("prediction"), Some(&Json::num(0.)));
        assert_eq!(bindings[1].get("prediction"), Some(&Json::Null));
        let weights = bindings[0].get("weights").unwrap().as_arr().unwrap();
        for w in weights {
            let a = w.as_arr().unwrap();
            assert_eq!(a[1].as_f64().unwrap() + a[3].as_f64().unwrap(), 1.);
        }
        assert_eq!(weights[0].as_arr().unwrap()[1], Json::num(1.));
        let detected = crate::spring::detect_spring_chains_json(&result).unwrap();
        assert_eq!(detected.get("chains").unwrap().as_arr().unwrap().len(), 2);
    }
    #[test]
    fn rejects_bad_inputs() {
        for guide in [
            "[]",
            "[[0,0,0],[0,0,0]]",
            r#"{"path":[[0,0,0],[1,1,1]],"samples":[-1]}"#,
            r#"{"path":[[0,0,0],[0,1,0]],"segments":17}"#,
        ] {
            let input =
                parse(&format!(r#"{{"anchor_parent":"Head","guides":[{guide}]}}"#)).unwrap();
            assert!(generate(&input).is_err())
        }
    }
}
