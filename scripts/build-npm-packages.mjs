#!/usr/bin/env node

import { chmod, copyFile, cp, mkdir, readFile, realpath, rm, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { gunzipSync, inflateRawSync } from "node:zlib";

import { targets } from "../npm/cli/lib/targets.js";

const packageName = "@mnemon-dev/mnemon-horizon";
const binaryBase = "mnemon-horizon";
const productLabel = "Mnemon Horizon";
const repoUrl = "git+https://github.com/mnemon-dev/horizon-rs.git";
const homepageUrl = "https://github.com/mnemon-dev/horizon-rs";
const scriptDirectory = path.dirname(fileURLToPath(import.meta.url));
const defaultRepositoryRoot = path.resolve(scriptDirectory, "..");

export async function stageNpmPackages({
  version,
  distDirectory,
  outputDirectory,
  repositoryRoot = defaultRepositoryRoot,
}) {
  const normalizedVersion = normalizeVersion(version);
  const distRoot = await realpath(path.resolve(distDirectory));
  const requestedOutput = path.resolve(outputDirectory);
  const outputRoot = path.join(
    await realpath(path.dirname(requestedOutput)),
    path.basename(requestedOutput),
  );
  requireChildPath(distRoot, outputRoot, "npm output directory");

  await rm(outputRoot, { recursive: true, force: true });
  await mkdir(outputRoot, { recursive: true });

  const staged = [];
  for (const target of targets) {
    const binaryBytes = await loadTargetBinary(distRoot, normalizedVersion, target);
    const platformVersion = `${normalizedVersion}-${target.id}`;
    const directory = path.join(outputRoot, target.id);
    const targetBinaryPath = path.join(directory, target.binary);
    await mkdir(path.dirname(targetBinaryPath), { recursive: true });
    await writeFile(targetBinaryPath, binaryBytes);
    if (target.platform !== "win32") {
      await chmod(targetBinaryPath, 0o755);
    }
    await copyNotices(repositoryRoot, directory);
    await writeJSON(path.join(directory, "package.json"), platformPackage(target, platformVersion));
    await writeFile(
      path.join(directory, "README.md"),
      platformReadme(target, platformVersion),
      "utf8",
    );
    staged.push({
      kind: "platform",
      id: target.id,
      alias: target.alias,
      name: packageName,
      version: platformVersion,
      tag: platformTag(normalizedVersion, target.id),
      directory,
    });
  }

  const cliDirectory = path.join(outputRoot, "cli");
  await copyCliSource(repositoryRoot, cliDirectory);
  const cliPackagePath = path.join(cliDirectory, "package.json");
  const cliPackage = JSON.parse(await readFile(cliPackagePath, "utf8"));
  delete cliPackage.private;
  cliPackage.version = normalizedVersion;
  cliPackage.optionalDependencies = Object.fromEntries(
    targets.map((target) => [
      target.alias,
      `npm:${packageName}@${normalizedVersion}-${target.id}`,
    ]),
  );
  await writeJSON(cliPackagePath, cliPackage);
  await copyNotices(repositoryRoot, cliDirectory);
  staged.push({
    kind: "cli",
    name: packageName,
    version: normalizedVersion,
    tag: releaseTag(normalizedVersion),
    directory: cliDirectory,
  });

  const manifest = { schemaVersion: 1, version: normalizedVersion, packages: staged };
  await writeJSON(path.join(outputRoot, "packages.json"), manifest);
  return manifest;
}

export function normalizeVersion(version) {
  const normalized = String(version ?? "").replace(/^v/, "");
  const semanticVersion =
    /^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$/;
  if (!semanticVersion.test(normalized)) {
    throw new Error(`Invalid npm release version: ${version}`);
  }
  return normalized;
}

export function releaseTag(version) {
  return version.includes("-") ? "next" : "latest";
}

function platformTag(version, id) {
  const channel = releaseTag(version);
  return channel === "latest" ? id : `${channel}-${id}`;
}

async function loadTargetBinary(distRoot, normalizedVersion, target) {
  const exeName = path.basename(target.binary);
  const ext = target.goos === "windows" ? ".zip" : ".tar.gz";
  const archiveName = `${binaryBase}_${normalizedVersion}_${target.goos}_${target.goarch}${ext}`;
  const archiveCandidate = path.join(distRoot, archiveName);

  const archivePath = await tryResolveChildFile(distRoot, archiveCandidate, "Release archive");
  if (archivePath) {
    const rawArchive = await readFile(archivePath);
    const extracted =
      ext === ".zip"
        ? extractFlatZipMember(rawArchive, exeName, archiveName)
        : extractFlatTarGzMember(rawArchive, exeName, archiveName);
    if (extracted.length === 0) {
      throw new Error(`Extracted empty ${exeName} from ${archiveName}`);
    }
    return extracted;
  }

  const rawBinaryCandidate = path.join(distRoot, target.id, exeName);
  const rawBinaryPath = await tryResolveChildFile(distRoot, rawBinaryCandidate, "Release binary");
  if (rawBinaryPath) {
    const bytes = await readFile(rawBinaryPath);
    if (bytes.length === 0) {
      throw new Error(`Release binary is empty: ${rawBinaryCandidate}`);
    }
    return bytes;
  }

  throw new Error(
    `Missing release artifact for ${target.goos}/${target.goarch}: expected ${archiveName} in ${distRoot}`,
  );
}

async function tryResolveChildFile(distRoot, candidate, label) {
  let resolved;
  try {
    resolved = await realpath(candidate);
  } catch (error) {
    if (error.code === "ENOENT") {
      return null;
    }
    throw error;
  }
  requireChildPath(distRoot, resolved, label);
  return resolved;
}

export function extractFlatTarGzMember(gzipBuffer, expectedName, archiveLabel = "tar.gz") {
  const tar = gunzipSync(gzipBuffer);
  let offset = 0;
  while (offset + 512 <= tar.length) {
    const header = tar.subarray(offset, offset + 512);
    if (header.every((byte) => byte === 0)) {
      break;
    }
    const name = readNullTerminatedUtf8(header.subarray(0, 100));
    const prefix = readNullTerminatedUtf8(header.subarray(345, 500));
    const fullName = prefix ? `${prefix}/${name}` : name;
    const sizeText = readNullTerminatedUtf8(header.subarray(124, 136)).trim();
    const size = sizeText === "" ? 0 : Number.parseInt(sizeText, 8);
    if (!Number.isSafeInteger(size) || size < 0) {
      throw new Error(`Invalid tar size header in ${archiveLabel} for ${fullName}`);
    }
    const typeFlag = header[156];
    const dataStart = offset + 512;
    const dataEnd = dataStart + size;
    if (dataEnd > tar.length) {
      throw new Error(`Truncated tar entry ${fullName} in ${archiveLabel}`);
    }
    if ((typeFlag === 0 || typeFlag === 0x30) && fullName === expectedName) {
      return Buffer.from(tar.subarray(dataStart, dataEnd));
    }
    offset = dataStart + Math.ceil(size / 512) * 512;
  }
  throw new Error(`Executable ${expectedName} not found in ${archiveLabel}`);
}

export function extractFlatZipMember(zipBuffer, expectedName, archiveLabel = "zip") {
  const minEocdOffset = Math.max(0, zipBuffer.length - 65557);
  let eocdOffset = -1;
  for (let pos = zipBuffer.length - 22; pos >= minEocdOffset; pos -= 1) {
    if (zipBuffer.readUInt32LE(pos) === 0x06054b50) {
      eocdOffset = pos;
      break;
    }
  }
  if (eocdOffset < 0) {
    throw new Error(`Missing ZIP End of Central Directory in ${archiveLabel}`);
  }
  const entryCount = zipBuffer.readUInt16LE(eocdOffset + 10);
  let cdOffset = zipBuffer.readUInt32LE(eocdOffset + 16);

  for (let i = 0; i < entryCount; i += 1) {
    if (cdOffset + 46 > zipBuffer.length || zipBuffer.readUInt32LE(cdOffset) !== 0x02014b50) {
      throw new Error(`Malformed ZIP Central Directory in ${archiveLabel}`);
    }
    const method = zipBuffer.readUInt16LE(cdOffset + 10);
    const compressedSize = zipBuffer.readUInt32LE(cdOffset + 20);
    const uncompressedSize = zipBuffer.readUInt32LE(cdOffset + 24);
    const nameLength = zipBuffer.readUInt16LE(cdOffset + 28);
    const extraLength = zipBuffer.readUInt16LE(cdOffset + 30);
    const commentLength = zipBuffer.readUInt16LE(cdOffset + 32);
    const localHeaderOffset = zipBuffer.readUInt32LE(cdOffset + 42);
    const name = zipBuffer.subarray(cdOffset + 46, cdOffset + 46 + nameLength).toString("utf8");

    if (name === expectedName) {
      if (
        localHeaderOffset + 30 > zipBuffer.length ||
        zipBuffer.readUInt32LE(localHeaderOffset) !== 0x04034b50
      ) {
        throw new Error(`Malformed ZIP Local File Header for ${name} in ${archiveLabel}`);
      }
      const lfNameLen = zipBuffer.readUInt16LE(localHeaderOffset + 26);
      const lfExtraLen = zipBuffer.readUInt16LE(localHeaderOffset + 28);
      const dataStart = localHeaderOffset + 30 + lfNameLen + lfExtraLen;
      const dataEnd = dataStart + compressedSize;
      if (dataEnd > zipBuffer.length) {
        throw new Error(`Truncated ZIP payload for ${name} in ${archiveLabel}`);
      }
      const payload = zipBuffer.subarray(dataStart, dataEnd);
      let output;
      if (method === 0) {
        output = Buffer.from(payload);
      } else if (method === 8) {
        output = inflateRawSync(payload);
      } else {
        throw new Error(`Unsupported ZIP compression method ${method} in ${archiveLabel}`);
      }
      if (output.length !== uncompressedSize) {
        throw new Error(
          `ZIP size mismatch for ${name} in ${archiveLabel}: expected ${uncompressedSize}, got ${output.length}`,
        );
      }
      return output;
    }

    cdOffset += 46 + nameLength + extraLength + commentLength;
  }
  throw new Error(`Executable ${expectedName} not found in ${archiveLabel}`);
}

function readNullTerminatedUtf8(slice) {
  const zero = slice.indexOf(0);
  return (zero >= 0 ? slice.subarray(0, zero) : slice).toString("utf8");
}

async function copyNotices(repositoryRoot, directory) {
  await copyFile(path.join(repositoryRoot, "LICENSE"), path.join(directory, "LICENSE"));
}

function requireChildPath(root, candidate, label) {
  const relative = path.relative(root, candidate);
  if (relative === "" || relative === ".." || relative.startsWith(`..${path.sep}`)) {
    throw new Error(`${label} must be inside ${root}`);
  }
}

function platformPackage(target, version) {
  return {
    name: packageName,
    version,
    description: `${productLabel} native binary for ${target.platform}/${target.arch}`,
    os: [target.platform],
    cpu: [target.arch],
    files: ["bin", "README.md", "LICENSE"],
    repository: {
      type: "git",
      url: repoUrl,
    },
    homepage: homepageUrl,
    license: "GPL-3.0-only",
    publishConfig: { access: "public" },
  };
}

function platformReadme(target, version) {
  return (
    `# ${productLabel} ${target.id}\n\n` +
    `Native ${target.platform}/${target.arch} artifact for ` +
    `\`${packageName}@${version}\`. Install \`${packageName}\` instead of this ` +
    `platform artifact directly.\n`
  );
}

async function copyCliSource(repositoryRoot, destination) {
  const source = path.join(repositoryRoot, "npm", "cli");
  await mkdir(destination, { recursive: true });
  for (const entry of ["bin", "lib"]) {
    await cp(path.join(source, entry), path.join(destination, entry), { recursive: true });
  }
  for (const entry of ["package.json", "targets.json", "README.md"]) {
    await copyFile(path.join(source, entry), path.join(destination, entry));
  }
}

async function writeJSON(file, value) {
  await writeFile(file, `${JSON.stringify(value, null, 2)}\n`, "utf8");
}

function parseArguments(argv) {
  const values = {};
  for (let index = 0; index < argv.length; index += 2) {
    const flag = argv[index];
    const value = argv[index + 1];
    if (!["--version", "--dist", "--output"].includes(flag) || value === undefined) {
      throw new Error("Usage: build-npm-packages --version <version> --dist <dir> --output <dir>");
    }
    values[flag.slice(2)] = value;
  }
  if (!values.version || !values.dist || !values.output) {
    throw new Error("Usage: build-npm-packages --version <version> --dist <dir> --output <dir>");
  }
  return values;
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  try {
    const args = parseArguments(process.argv.slice(2));
    const manifest = await stageNpmPackages({
      version: args.version,
      distDirectory: args.dist,
      outputDirectory: args.output,
    });
    process.stdout.write(
      `Staged ${manifest.packages.length} npm artifacts for ${manifest.version}.\n`,
    );
  } catch (error) {
    process.stderr.write(`${error.message}\n`);
    process.exitCode = 1;
  }
}
