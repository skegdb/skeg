//! A fault in the destination's enumeration ends the verification without
//! a verdict: before a shard's first record, in the middle, and after its
//! last record but before the answer that ends it. An I/O error and an
//! enumeration cut short are failures; the engine's refusal of memory is the
//! run's refusal, typed, so `convert` ends it out of budget.

use super::*;
use crate::convert::{create_destination, lock_source};
use crate::failpoint::WriteFailpoint::{self, VerifyEnumerationError, VerifyEnumerationInterrupted, VerifyEnumerationRefused};
use crate::failpoint::{arm_at, disarm_at, fired_at};

use super::tests::unpack;

fn refusal(e: &io::Error) -> Option<&Refusal> {
    e.get_ref().and_then(|inner| inner.downcast_ref::<Refusal>())
}

#[tokio::test(flavor = "multi_thread")]
async fn a_fault_in_the_destinations_enumeration_never_verifies() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let src = unpack("store-0.7.2.tgz");
    let out = tempfile::TempDir::new().unwrap();
    let to = out.path().join("converted");
    let locks = lock_source(&src.path().join("data")).unwrap();
    let dest = create_destination(&locks, &to).unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    let budget = crate::convert::budget::test_budget();
    let content = read_source(&locks, &budget, scratch.path()).await.unwrap().unwrap();
    let (kv, _) = destination_kv(&content, PrefixedKeys::Undeclared).unwrap();
    write(&locks, &dest, 8, &content, &kv, &budget, Writer::Materialised, PrefixedKeys::Undeclared).await.unwrap();
    assert!(verify(&dest, 8, &content, &kv, &budget).await.unwrap().is_empty(), "the untouched destination");
    // Each shard's records, as its enumeration counts them: keys, then rows.
    let counts: Vec<(usize, usize)> = {
        let s = ShardSet::open_for_conversion(&to, 8, true, crate::memory::MemoryGovernor::unlimited_for_tests()).unwrap();
        let held = s.contents().await.unwrap();
        s.shutdown().await.unwrap();
        held.iter().map(|sh| (sh.keys.len(), sh.indexes.iter().map(|ix| ix.rows.len()).sum::<usize>())).collect()
    };
    let last = counts.len() - 1;
    let ((keys, rows), (lk, lr)) = (counts[0], counts[last]);
    assert!(keys > 1 && rows > 1, "a shard with keys and rows to cut between: {counts:?}");
    let at = |shard: usize, k: usize| format!("{}:{k}", to.join(format!("shard-{shard}")).display());
    // First record, among the keys, first row, among the rows, after the last.
    let positions = [(0, 0), (0, keys / 2), (0, keys), (0, keys + rows / 2), (0, keys + rows), (last, lk + lr)];
    let faults: [(WriteFailpoint, bool); 3] = [(VerifyEnumerationError, false), (VerifyEnumerationRefused, true), (VerifyEnumerationInterrupted, false)];
    for (fp, refused) in faults {
        for (shard, k) in positions {
            let key = at(shard, k);
            arm_at(fp, &key);
            let r = verify(&dest, 8, &content, &kv, &budget).await;
            disarm_at(fp, &key);
            assert!(fired_at(fp, &key), "{fp:?} at {key} never reached");
            let e = r.expect_err(&format!("{fp:?} at {key}: a verdict from a cut enumeration"));
            assert_eq!(refusal(&e).is_some(), refused, "{fp:?} at {key}: {e}");
        }
    }
    assert!(verify(&dest, 8, &content, &kv, &budget).await.unwrap().is_empty(), "the destination after the faults");
}

/// The run's outcome, not only the verification's error: the engine's
/// refusal ends the conversion out of budget, a read error fails it.
#[tokio::test(flavor = "multi_thread")]
async fn the_conversion_ends_out_of_budget_on_a_refusal_in_its_verification() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let src = unpack("store-0.7.2.tgz");
    for (fp, refused) in [(VerifyEnumerationRefused, true), (VerifyEnumerationError, false)] {
        let out = tempfile::TempDir::new().unwrap();
        let to = out.path().join("converted");
        let locks = lock_source(&src.path().join("data")).unwrap();
        let dest = create_destination(&locks, &to).unwrap();
        let key = format!("{}:0", to.join("shard-0").display());
        arm_at(fp, &key);
        let r = convert(&locks, &dest, PrefixedKeys::Undeclared, &crate::convert::budget::test_budget(), Writer::Materialised).await;
        disarm_at(fp, &key);
        assert!(fired_at(fp, &key), "{fp:?} never reached");
        match (r, refused) {
            (Ok(Converted::OutOfBudget(_)), true) | (Err(_), false) => {}
            (r, _) => panic!("{fp:?}: {:?}", r.map(|c| matches!(c, Converted::Verified(_)))),
        }
    }
}
