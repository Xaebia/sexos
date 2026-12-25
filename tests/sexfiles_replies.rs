#[path = "../servers/sexfiles/src/reply_queue.rs"]
mod reply_queue;
use reply_queue::Replies;

fn sent(q: &mut Replies, refuse: &[u32]) -> Vec<(u32, u64)> {
    let mut out = Vec::new();
    q.poll(|to, word| { if refuse.contains(&to) { return false; } out.push((to, word)); true });
    out
}

/// x17 v638: a program ended in the middle of a read. Files' answer waited for the row,
/// and the next program there took it as the answer to its own request of that number.
#[test]
fn an_answer_never_outlives_the_run_that_asked() {
    let mut q = Replies::new();
    assert!(q.push(43, 3) && q.push(9, 1) && q.push(43, 4) && q.push(9, 2));
    assert_eq!(sent(&mut q, &[43, 9]), []);
    assert_eq!(q.forget(43), 2);
    // The row's next run gets only its own answers.
    assert!(q.push(43, 1));
    assert_eq!(sent(&mut q, &[]), [(9, 1), (9, 2), (43, 1)]);
    assert!(q.is_empty());
    assert_eq!(q.forget(43), 0);
}

#[test]
fn a_waiting_caller_keeps_its_order_and_holds_up_no_one() {
    let mut q = Replies::new();
    assert!(q.push(43, 1) && q.push(9, 1) && q.push(43, 2));
    assert_eq!(sent(&mut q, &[43]), [(9, 1)]);
    assert_eq!(q.owed(), (2, 43, 43));
    // A place freed in front must not let a newer answer go first.
    assert!(q.push(43, 3));
    assert_eq!(sent(&mut q, &[]), [(43, 1), (43, 2), (43, 3)]);
}

#[test]
fn a_full_queue_says_so() {
    let mut q = Replies::new();
    for i in 0..64 { assert!(q.push(9, i)); }
    assert!(!q.push(43, 0));
    q.forget(9);
    assert!(q.push(43, 0));
}
