//! The skeg quickstart through the Rust client.
//!
//!     cargo run -- write    create the index, add, search, update, delete
//!     cargo run -- check    after a restart: everything is still there
//!
//! Connection settings come from the environment: SKEG_CLIENT__ADDR
//! (host:port, default 127.0.0.1:6379), SKEG_CLIENT__USER and
//! SKEG_CLIENT__PASSWORD_FILE.

use std::fmt::Debug;

use skeg_client::metadata::{self, Metadata, Value};
use skeg_client::resp::{Backend, Client, ConnectOptions, Hit, IndexSpec, Search};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const STATE: &str = "quickstart.incarnation";

/// Vector i: 1.0 at position i mod 8, and 0.01, 0.02, ... elsewhere.
fn vec(i: u64) -> Vec<f32> {
    (0..8).map(|j| if j == i % 8 { 1.0 } else { 0.01 * (j + 1) as f32 }).collect()
}

fn meta(lang: &str, year: i64) -> Metadata {
    [("lang".to_owned(), Value::from(lang)), ("year".to_owned(), Value::Int(year))].into()
}

fn ids(hits: &[Hit]) -> Vec<u64> {
    let mut v: Vec<u64> = hits.iter().map(|h| h.id).collect();
    v.sort_unstable();
    v
}

fn expect<T: PartialEq + Debug>(step: &str, what: &str, got: T, want: T) -> Result<()> {
    if got == want {
        Ok(())
    } else {
        Err(format!("{step} failed: {what}: got {got:?}, expected {want:?}").into())
    }
}

async fn write(c: &mut Client) -> Result<()> {
    let w = "write";
    let spec = IndexSpec { dim: 8, kind: "tq2".into(), backend: Backend::Disk, l: None, if_not_exists: false };
    c.vindex_create("docs", &spec).await?;
    let info = c.vindex_info("docs").await?.ok_or("write failed: index docs not created")?;
    expect(w, "persistence", info.text("persistence").as_deref(), Some("durable"))?;
    println!("created index docs: dim 8, tq2, disk, durable");

    for i in 1..=6 {
        let lang = if i % 2 == 1 { "en" } else { "it" };
        c.vset("docs", i, &vec(i), Some(&meta(lang, 2018 + i as i64))).await?;
    }
    println!("added vectors 1-6");

    let it = metadata::eq("lang", "it")?;
    let by_lang = Search { with_payload: true, filter: Some(&it), ..Default::default() };
    expect(w, "lang = it", ids(&c.vsearch("docs", &vec(2), 10, &by_lang).await?), vec![2, 4, 6])?;
    println!("lang = it -> [2, 4, 6]");
    let recent = metadata::ge("year", 2023)?;
    let by_year = Search { filter: Some(&recent), ..Default::default() };
    expect(w, "year >= 2023", ids(&c.vsearch("docs", &vec(5), 10, &by_year).await?), vec![5, 6])?;
    println!("year >= 2023 -> [5, 6]");

    // Writing an existing id replaces its vector and its metadata.
    c.vset("docs", 3, &vec(7), Some(&meta("it", 2030))).await?;
    expect(w, "delete 4 found it", c.vdel("docs", 4).await?, true)?;
    println!("updated vector 3, deleted vector 4");
    expect(w, "lang = it", ids(&c.vsearch("docs", &vec(2), 10, &by_lang).await?), vec![2, 3, 6])?;
    println!("lang = it -> [2, 3, 6]");

    std::fs::write(STATE, info.text("incarnation").ok_or("write failed: no incarnation")?)?;
    println!("incarnation saved to {STATE}");
    Ok(())
}

async fn check(c: &mut Client) -> Result<()> {
    let ch = "check";
    let info = c.vindex_info("docs").await?.ok_or("check failed: index docs not found")?;
    let saved = std::fs::read_to_string(STATE).ok();
    expect(ch, "incarnation", info.text("incarnation"), saved)?;
    println!("index docs adopted: same incarnation as before the restart");

    expect(ch, "vector 1", c.vget("docs", 1).await?, Some(vec(1)))?;
    expect(ch, "vector 3", c.vget("docs", 3).await?, Some(vec(7)))?;
    expect(ch, "vector 4", c.vget("docs", 4).await?, None)?;
    println!("vector 3 holds its update, vector 4 is gone");

    let it = metadata::eq("lang", "it")?;
    let by_lang = Search { with_payload: true, filter: Some(&it), ..Default::default() };
    let found = c.vsearch("docs", &vec(3), 10, &by_lang).await?;
    expect(ch, "lang = it", ids(&found), vec![2, 3, 6])?;
    let meta_of = |id| found.iter().find(|h| h.id == id).and_then(Hit::metadata);
    expect(ch, "metadata of 3", meta_of(3), Some(meta("it", 2030)))?;
    expect(ch, "metadata of 2", meta_of(2), Some(meta("it", 2020)))?;
    println!("lang = it -> [2, 3, 6]");
    println!("vector 3 has lang=it year=2030");
    let en = metadata::eq("lang", "en")?;
    let by_en = Search { filter: Some(&en), ..Default::default() };
    expect(ch, "lang = en", ids(&c.vsearch("docs", &vec(1), 10, &by_en).await?), vec![1, 5])?;
    println!("lang = en -> [1, 5]");
    let all = ids(&c.vsearch("docs", &vec(4), 10, &Search::default()).await?);
    expect(ch, "4 deleted", all.contains(&4), false)?;
    Ok(())
}

async fn run(step: &str) -> Result<()> {
    let addr = std::env::var("SKEG_CLIENT__ADDR").unwrap_or_else(|_| "127.0.0.1:6379".into());
    let user = std::env::var("SKEG_CLIENT__USER").map_err(|_| "set SKEG_CLIENT__USER")?;
    let file = std::env::var("SKEG_CLIENT__PASSWORD_FILE").map_err(|_| "set SKEG_CLIENT__PASSWORD_FILE")?;
    let password = std::fs::read_to_string(&file).map_err(|e| format!("password file {file}: {e}"))?;
    // A password file may end with one newline; it is not part of the password.
    let password = password.strip_suffix('\n').unwrap_or(&password).to_owned();
    let opts = ConnectOptions { user: Some(user.clone()), password: Some(password), ..Default::default() };
    let mut c = Client::connect(addr.as_str(), &opts).await?;
    c.capabilities().await?; // remembers the server's payload limit
    println!("connected to {addr} as {user}");
    match step {
        "write" => write(&mut c).await?,
        _ => check(&mut c).await?,
    }
    println!("{step} ok");
    Ok(())
}

#[tokio::main]
async fn main() {
    let step = std::env::args().nth(1).unwrap_or_default();
    if step != "write" && step != "check" {
        eprintln!("usage: quickstart write|check");
        std::process::exit(2);
    }
    if let Err(e) = run(&step).await {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
