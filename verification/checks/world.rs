use std::fs;
use vectis_world::validate_world;

#[test]
fn review_syntax_diagnostic_points_to_bad_line() {
    let path = std::env::temp_dir().join(format!("vectis-invalid-{}.vworld", std::process::id()));
    let input = "schema_version 1\r\n// 说明\r\nchunk_size 256.0\r\n}\r\n";
    fs::write(&path, input).unwrap();
    let report = validate_world(&path);
    fs::remove_file(&path).unwrap();
    let issue = report
        .issues
        .iter()
        .find(|i| i.code == "KDL_SYNTAX_ERROR")
        .expect("syntax error");
    let location = issue.location.as_ref().expect("location");
    assert_eq!(location.start_line, 4, "bad closing brace is on line 4");
}

#[test]
fn review_bad_type_on_a_known_entity_is_reported() {
    let dir = std::env::temp_dir().join(format!("vectis-bad-type-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let world = dir.join("world.vworld");
    let layer = dir.join("base.vlayer");
    let edit = dir.join("edit.vlayer");
    fs::write(&world, "schema_version 1\nlayers {\n layer \"base\" path=\"base.vlayer\"\n layer \"edit\" path=\"edit.vlayer\"\n}\n").unwrap();
    fs::write(&layer, "schema_version 1\nentity \"a\" {\n asset \"builtin:box\"\n position x=1.0 y=1.0 z=1.0\n half_extents x=1.0 y=1.0 z=1.0\n}\n").unwrap();
    fs::write(
        &edit,
        "schema_version 1\noverride \"a\" {\n position x=\"bad\"\n}\n",
    )
    .unwrap();
    let report = validate_world(&world);
    for file in [world, layer, edit] {
        fs::remove_file(file).unwrap();
    }
    fs::remove_dir(dir).unwrap();
    assert!(!report.valid);
    let issue = report
        .issues
        .iter()
        .find(|i| i.code == "FIELD_TYPE_ERROR")
        .expect("type error");
    let location = issue.location.as_ref().expect("location");
    assert_eq!(location.layer, "edit");
    assert_eq!(location.field_path, "position.x");
    assert_eq!(location.start_line, 3);
}
