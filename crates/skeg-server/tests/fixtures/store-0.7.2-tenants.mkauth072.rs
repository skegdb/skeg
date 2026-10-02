//! An auth store as skeg 0.7.2 writes it: built as an example inside the
//! v0.7.2 workspace, with its Cargo.lock and its own skeg-tenant.
//!
//!   mkauth072 <auth.kdb> <user>:<tenant name>:<password>...
//!     prints  tenant\t<user>\t<tenant id hex, as stored>
use skeg_tenant::TenantId;
use skeg_tenant::auth::password::hash_password;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut store = skeg_tenant::AuthStore::open(&a[1]).unwrap();
    for spec in &a[2..] {
        let mut p = spec.splitn(3, ':');
        let (user, tenant, password) = (p.next().unwrap(), p.next().unwrap(), p.next().unwrap());
        let id = TenantId::from_name(tenant);
        store.upsert(user, id, hash_password(password.as_bytes()).unwrap());
        let hex: String = id.as_bytes().iter().map(|b| format!("{b:02x}")).collect();
        println!("tenant\t{user}\t{hex}");
    }
    store.save().unwrap();
}
