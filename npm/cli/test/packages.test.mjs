import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { deflateRawSync, gzipSync } from "node:zlib";

import {
  normalizeVersion,
  releaseTag,
  stageNpmPackages,
} from "../../../scripts/build-npm-packages.mjs";
import { targets } from "../lib/targets.js";

function makeSingleFileTarGz(entryName, payloadBuffer) {
  const header = Buffer.alloc(512, 0);
  header.write(entryName, 0, "utf8");
  header.write("0000755\0", 100, "ascii");
  header.write("0000000\0", 108, "ascii");
  header.write("0000000\0", 116, "ascii");
  header.write(`${payloadBuffer.length.toString(8).padStart(11, "0")}\0`, 124, "ascii");
  header.write("00000000000\0", 136, "ascii");
  header.fill(0x20, 148, 156);
  header[156] = 0x30;
  header.write("ustar\0", 257, "ascii");
  header.write("00", 263, "ascii");
  let checksum = 0;
  for (let i = 0; i < 512; i += 1) {
    checksum += header[i];
  }
  header.write(`${checksum.toString(8).padStart(6, "0")}\0 `, 148, "ascii");
  const paddedSize = Math.ceil(payloadBuffer.length / 512) * 512;
  const body = Buffer.alloc(paddedSize, 0);
  payloadBuffer.copy(body, 0);
  const eof = Buffer.alloc(1024, 0);
  return gzipSync(Buffer.concat([header, body, eof]));
}

function makeSingleFileZip(entryName, payloadBuffer) {
  const nameBuf = Buffer.from(entryName, "utf8");
  const compressed = deflateRawSync(payloadBuffer);

  const local = Buffer.alloc(30 + nameBuf.length);
  local.writeUInt32LE(0x04034b50, 0);
  local.writeUInt16LE(20, 4);
  local.writeUInt16LE(0, 6);
  local.writeUInt16LE(8, 8);
  local.writeUInt32LE(0, 14);
  local.writeUInt32LE(compressed.length, 18);
  local.writeUInt32LE(payloadBuffer.length, 22);
  local.writeUInt16LE(nameBuf.length, 26);
  local.writeUInt16LE(0, 28);
  nameBuf.copy(local, 30);

  const cdOffset = local.length + compressed.length;
  const cd = Buffer.alloc(46 + nameBuf.length);
  cd.writeUInt32LE(0x02014b50, 0);
  cd.writeUInt16LE(20, 4);
  cd.writeUInt16LE(20, 6);
  cd.writeUInt16LE(0, 8);
  cd.writeUInt16LE(8, 10);
  cd.writeUInt32LE(0, 16);
  cd.writeUInt32LE(compressed.length, 20);
  cd.writeUInt32LE(payloadBuffer.length, 24);
  cd.writeUInt16LE(nameBuf.length, 28);
  cd.writeUInt32LE(0, 42);
  nameBuf.copy(cd, 46);

  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054b50, 0);
  eocd.writeUInt16LE(1, 8);
  eocd.writeUInt16LE(1, 10);
  eocd.writeUInt32LE(cd.length, 12);
  eocd.writeUInt32LE(cdOffset, 16);

  return Buffer.concat([local, compressed, cd, eocd]);
}

test("release versions and dist tags are deterministic", () => {
  assert.equal(normalizeVersion("v1.2.3"), "1.2.3");
  assert.equal(normalizeVersion("1.2.3-rc.1"), "1.2.3-rc.1");
  assert.equal(releaseTag("1.2.3"), "latest");
  assert.equal(releaseTag("1.2.3-rc.1"), "next");
  assert.throws(() => normalizeVersion("latest"), /Invalid npm release version/);
});

test("release archives become pinned npm platform aliases", async (t) => {
  const temporary = await mkdtemp(path.join(os.tmpdir(), "mnemon-horizon-npm-packages-"));
  t.after(() => rm(temporary, { recursive: true, force: true }));
  const dist = path.join(temporary, "dist");
  await mkdir(dist, { recursive: true });

  for (const target of targets) {
    const exeName = path.basename(target.binary);
    const payload = Buffer.from(`binary:${target.id}`, "utf8");
    if (target.goos === "windows") {
      const archive = path.join(dist, `mnemon-horizon_1.2.3_${target.goos}_${target.goarch}.zip`);
      await writeFile(archive, makeSingleFileZip(exeName, payload));
    } else {
      const archive = path.join(dist, `mnemon-horizon_1.2.3_${target.goos}_${target.goarch}.tar.gz`);
      await writeFile(archive, makeSingleFileTarGz(exeName, payload));
    }
  }

  const output = path.join(dist, "npm");
  const manifest = await stageNpmPackages({
    version: "v1.2.3",
    distDirectory: dist,
    outputDirectory: output,
  });

  assert.equal(manifest.packages.length, 7);
  assert.equal(manifest.packages.at(-1).kind, "cli");
  const license = await readFile(new URL("../../../LICENSE", import.meta.url), "utf8");
  assert.match(license, /GNU GENERAL PUBLIC LICENSE/);
  for (const artifact of manifest.packages) {
    assert.equal(await readFile(path.join(artifact.directory, "LICENSE"), "utf8"), license);
    const metadata = JSON.parse(await readFile(path.join(artifact.directory, "package.json"), "utf8"));
    assert.equal(metadata.license, "GPL-3.0-only");
    assert.ok(metadata.files.includes("LICENSE"), `${artifact.id ?? "cli"} excludes LICENSE`);
  }

  const cli = JSON.parse(await readFile(path.join(output, "cli", "package.json"), "utf8"));
  assert.equal(cli.name, "@mnemon-dev/mnemon-horizon");
  assert.equal(cli.version, "1.2.3");
  assert.equal(cli.private, undefined);
  assert.equal(
    cli.optionalDependencies["@mnemon-dev/mnemon-horizon-darwin-arm64"],
    "npm:@mnemon-dev/mnemon-horizon@1.2.3-darwin-arm64",
  );
  const platform = JSON.parse(
    await readFile(path.join(output, "linux-x64", "package.json"), "utf8"),
  );
  assert.equal(platform.name, "@mnemon-dev/mnemon-horizon");
  assert.equal(platform.version, "1.2.3-linux-x64");
  assert.deepEqual(platform.os, ["linux"]);
  assert.deepEqual(platform.cpu, ["x64"]);
  assert.equal(
    await readFile(path.join(output, "linux-x64", "bin", "mnemon-horizon"), "utf8"),
    "binary:linux-x64",
  );
  assert.equal(
    await readFile(path.join(output, "win32-x64", "bin", "mnemon-horizon.exe"), "utf8"),
    "binary:win32-x64",
  );
});

test("symlinked archives escaping dist fail closed", async (t) => {
  if (process.platform === "win32") {
    return;
  }
  const temporary = await mkdtemp(path.join(os.tmpdir(), "mnemon-horizon-npm-escape-"));
  t.after(() => rm(temporary, { recursive: true, force: true }));
  const dist = path.join(temporary, "dist");
  const outside = path.join(temporary, "outside.tar.gz");
  await mkdir(dist, { recursive: true });
  await writeFile(outside, makeSingleFileTarGz("mnemon-horizon", Buffer.from("outside")));
  for (const target of targets) {
    const ext = target.goos === "windows" ? ".zip" : ".tar.gz";
    await symlink(
      outside,
      path.join(dist, `mnemon-horizon_1.2.3_${target.goos}_${target.goarch}${ext}`),
    );
  }
  await assert.rejects(
    stageNpmPackages({
      version: "1.2.3",
      distDirectory: dist,
      outputDirectory: path.join(dist, "npm"),
    }),
    /Release archive must be inside/,
  );
});
