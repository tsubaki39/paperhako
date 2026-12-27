use paperhako::{DType, Error, Gguf, PackedMatrix, Result, gguf::Value};

fn string(bytes: &mut Vec<u8>, text: &str) {
    bytes.extend((text.len() as u64).to_le_bytes());
    bytes.extend(text.as_bytes());
}

fn tensor(bytes: &mut Vec<u8>, name: &str, dims: &[u64], ty: u32, offset: u64) {
    string(bytes, name);
    bytes.extend((dims.len() as u32).to_le_bytes());
    for d in dims {
        bytes.extend(d.to_le_bytes());
    }
    bytes.extend(ty.to_le_bytes());
    bytes.extend(offset.to_le_bytes());
}

fn model(bias: &str, offset: u64) -> Vec<u8> {
    let mut v = b"GGUF".to_vec();
    v.extend(3u32.to_le_bytes());
    v.extend(2u64.to_le_bytes());
    v.extend(2u64.to_le_bytes());
    string(&mut v, "general.alignment");
    v.extend(4u32.to_le_bytes());
    v.extend(16u32.to_le_bytes());
    string(&mut v, "labels");
    v.extend(9u32.to_le_bytes());
    v.extend(8u32.to_le_bytes());
    v.extend(2u64.to_le_bytes());
    string(&mut v, "猫");
    string(&mut v, "犬");
    // Descriptors are in reverse order relative to the tensor data.
    tensor(&mut v, bias, &[2], 0, offset);
    tensor(&mut v, "w", &[32, 2], 2, 0);
    v.resize(v.len().next_multiple_of(16), 0);
    let mut data = [-8.; 64];
    data[32..].fill(4.);
    v.extend(
        PackedMatrix::new(&data, [2, 32], DType::Q4_0)
            .unwrap()
            .as_bytes(),
    );
    v.extend([0; 12]);
    v.extend(0.5f32.to_le_bytes());
    v.extend(1.0f32.to_le_bytes());
    v
}

#[test]
fn unaligned_model_borrows_weights_and_bias() -> Result<()> {
    let mut raw = vec![0];
    raw.extend(model("b", 48));
    let g = Gguf::parse(&raw[1..])?;
    assert_eq!(g.alignment(), 16);
    let Some(Value::Array(labels)) = g.value("labels") else {
        panic!()
    };
    assert_eq!(
        labels.into_iter().collect::<Vec<_>>(),
        [Value::String("猫"), Value::String("犬")]
    );
    let w = g.weight("w")?;
    assert_eq!(w.shape().dims(), [2, 32]);
    assert_eq!(w.as_bytes().as_ptr(), raw[raw.len() - 56..].as_ptr());
    let mut rows = [0.; 64];
    w.as_matrix().gather(&[1, 0], &mut rows)?;
    assert_eq!(rows[..32], [4.; 32]);
    assert_eq!(rows[32..], [-8.; 32]);
    let mut out = [0.; 2];
    g.linear_with_bias("w", "b")?
        .forward_one_into(&[1.; 32], &mut out)?;
    assert_eq!(out, [-255.5, 129.]);
    assert!(g.linear_with_bias("w", "missing").is_err());
    Ok(())
}

#[test]
fn malformed_headers_and_ranges_are_rejected() {
    assert_eq!(DType::try_from(999), Err(Error::UnsupportedType(999)));
    let mut bytes = model("b", 48);
    assert!(Gguf::parse(&bytes[..bytes.len() - 1]).is_err());
    assert!(Gguf::parse(&model("w", 48)).is_err()); // duplicate name
    assert!(Gguf::parse(&model("b", 16)).is_err()); // overlap
    assert!(Gguf::parse(&model("b", 47)).is_err()); // alignment
    bytes[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(Gguf::parse(&bytes).is_err());
}

#[test]
fn k_quants_match_reference() -> Result<()> {
    let gguf = Gguf::parse(include_bytes!("data/k.gguf"))?;
    let expected = include_bytes!("data/k.f32").as_chunks::<1024>().0;
    assert_eq!(gguf.weights().len(), 3);
    assert_eq!(expected.len(), 3);
    for ((w, bytes), dtype) in
        gguf.weights()
            .iter()
            .zip(expected)
            .zip([DType::Q4_K, DType::Q5_K, DType::Q6_K])
    {
        assert_eq!(w.dtype(), dtype);
        let mut row = [0.; 256];
        w.copy_to(&mut row)?;
        assert_eq!(row.map(f32::to_le_bytes).as_flattened(), bytes);
    }
    Ok(())
}

#[cfg(all(feature = "mmap", not(target_family = "wasm"), not(miri)))]
#[test]
fn mapped_weights_share_storage_and_check_ranges()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    use std::{fs, io::Write};
    let path = std::env::temp_dir().join(format!("paperhako-{}.gguf", std::process::id()));
    let mut file = fs::File::create_new(&path)?;
    file.write_all(&model("b", 48))?;
    // SAFETY: this test owns the new file and never modifies it after mapping.
    let mapped = unsafe { paperhako::MappedWeights::map(&file)? };
    drop(file);
    let offset = mapped.as_bytes().len() - 56;
    let w = mapped.gguf()?.weight("w")?;
    assert_eq!(w.as_bytes().as_ptr(), mapped.as_bytes()[offset..].as_ptr());
    assert!(mapped.matrix(usize::MAX, [1, 1], DType::F16).is_err());
    drop(mapped);
    fs::remove_file(path)?;
    Ok(())
}

#[test]
fn optional_and_required_lookups_and_decoding() -> Result<()> {
    let bytes = model("b", 48);
    let model = Gguf::parse(&bytes)?;
    assert!(model.get_weight("fc.weight").is_none());
    let missing = model.weight("fc.weight").unwrap_err();
    assert_eq!(missing, Error::MissingWeight("fc.weight".into()));
    assert!(missing.to_string().contains("fc.weight"));
    let bias = model.get_weight("b").unwrap();
    assert_eq!(bias.decode()?.dims(), [2]);
    assert_eq!(bias.decode()?.as_slice(), [0.5, 1.]);
    assert_eq!(bias.as_matrix().decode()?.dims(), [1, 2]);
    let layer = model.linear_with_bias("w", "b")?;
    drop(model);
    assert_eq!(layer.forward(&[1.; 32])?, [-255.5, 129.]);
    Ok(())
}
