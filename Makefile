# massv2-go — lint, security, and test automation.
#
# `make help` lists every public target alphabetically with its one-line
# description. The listing is generated from the `## target: description`
# comments below, so a new target documents itself by carrying one.
#
# MODULE SETTINGS holds what legitimately differs between Go modules that share
# this layout; COMMON SETTINGS and the targets are the same in every module,
# except for targets whose description comment begins "Module-specific.", and
# change in all of them together.
#
# Every target is phony; there are no file-based rules, because the Go toolchain
# already does its own staleness tracking and a second layer of it here would
# only ever be wrong.
#
# Every tool a target runs comes from PATH. The repository's mise.toml pins each
# one, together with the Go toolchain, and `mise install` provisions them all.


###############################################################################
# MODULE SETTINGS

APP := massv2-go

# The build-tag sets the type-checked analyses run under, one pass per set; the
# literal "untagged" names the default set, which has no -tags flag. A
# type-checked analysis sees only the packages its tags select, so list every
# build tag the module's files use.
ANALYSIS_TAG_SETS := untagged

# Git pathspecs that exclude generated Go code from formatting and spelling
# checks, such as ':!:internal/gen/'. goimports rewrites generated files however
# it finds them, and gofumpt applies its stricter rules to any file handed to it
# by path.
GENERATED_PATHSPECS :=

# Checks `ci` runs before the common ones.
CI_EXTRA_CHECKS :=


###############################################################################
# COMMON SETTINGS

BUILD_DIR := dist

# The command that lists the hand-written Go files in this module: every Go file
# Git does not ignore, including new files not yet added, except vendored code,
# test fixtures under testdata, and the generated code GENERATED_PATHSPECS names.
GO_FILES = git ls-files --cached --others --exclude-standard '*.go' \
	':(exclude,glob)**/vendor/**' ':(exclude,glob)**/testdata/**' \
	$(GENERATED_PATHSPECS)

.DEFAULT_GOAL := help
.PHONY: ci clean dependencies-upgrade format help lint security security-gosec security-govulncheck test test-all test-units


###############################################################################
# TARGETS

## ci: run the pull-request gate — lint, security, unit tests
ci: $(CI_EXTRA_CHECKS) lint security test-units

## clean: remove build artifacts and the test cache
clean:
	rm -rf $(BUILD_DIR)
	go clean -testcache

## dependencies-upgrade: upgrade every dependency to its latest version, then tidy
#
# Only this module's dependencies. The tools are pinned in mise.toml and upgraded
# there with `mise upgrade --bump --exclude go`.
dependencies-upgrade:
	go get -u ./...
	go mod tidy

## format: rewrite the hand-written Go files with goimports, then gofumpt
format:
	@files=$$($(GO_FILES)); \
	if [ -n "$$files" ]; then goimports -w $$files && gofumpt -w $$files; fi

## help: list the available targets
#
# Sorting happens on the target name alone, before the description is joined back
# on. Sorting the whole "name: description" line instead puts `test` after
# `test-units`, because ':' sorts above '-' in ASCII.
help:
	@echo "$(APP) — available targets:"
	@echo
	@grep -hE '^## [a-z0-9-]+:' $(MAKEFILE_LIST) \
		| sed -e 's/^## //' \
		| awk -F': ' '{ printf "%s\t%s\n", $$1, $$2 }' \
		| sort \
		| awk -F'\t' '{ printf "  %-22s %s\n", $$1, $$2 }'

## lint: check formatting, run the analyzers per build-tag set, then check spelling
#
# The formatters run in check mode, so lint never mutates the tree and is safe in
# CI and in a pre-commit hook. The type-checked analyzers run once per entry in
# ANALYSIS_TAG_SETS. go vet, staticcheck, and errcheck take a -tags flag;
# ineffassign and exhaustive have none and read the tags from GOFLAGS instead.
# errcheck's -asserts catches unchecked type assertions, and -blank is
# deliberately not set, because a justified discard is written `_ = f()`.
# exhaustive's -d accepts a default case as exhaustive.
#
# go-errorlint is pinned but not run: v1.8.0 cannot load packages compiled by
# Go 1.27. Add `GOFLAGS="$$goflags" go-errorlint -errorf ./...` to the loop once
# a release can.
lint:
	@files=$$($(GO_FILES)); \
	for formatter in goimports gofumpt; do \
		echo "==> $$formatter"; \
		offenders=$$([ -z "$$files" ] || $$formatter -l $$files); \
		if [ -n "$$offenders" ]; then \
			echo "not $$formatter-formatted:"; echo "$$offenders"; \
			echo "run: make format"; exit 1; \
		fi; \
	done
	@for tags in $(ANALYSIS_TAG_SETS); do \
		if [ "$$tags" = "untagged" ]; then flag=""; goflags="$$GOFLAGS"; \
		else flag="-tags=$$tags"; goflags="$$GOFLAGS -tags=$$tags"; fi; \
		echo "==> go vet ($$tags)"; go vet $$flag ./... || exit 1; \
		echo "==> staticcheck ($$tags)"; staticcheck $$flag ./... || exit 1; \
		echo "==> errcheck ($$tags)"; errcheck -asserts $$flag ./... || exit 1; \
		echo "==> ineffassign ($$tags)"; GOFLAGS="$$goflags" ineffassign ./... || exit 1; \
		echo "==> exhaustive ($$tags)"; GOFLAGS="$$goflags" exhaustive -d ./... || exit 1; \
	done
	@echo "==> misspell"
	@files=$$($(GO_FILES)); [ -z "$$files" ] || misspell -locale US -source=go -error $$files
	@echo "==> typos"
	@typos --locale en-us

## security: run every security scanner — gosec, then govulncheck
security: security-gosec security-govulncheck

## security-gosec: scan for insecure code patterns per build-tag set
#
# Once per entry in ANALYSIS_TAG_SETS, because gosec analyzes only the files the
# tags select. gosec ignores GOFLAGS, so the tags go on its own -tags flag.
security-gosec:
	@for tags in $(ANALYSIS_TAG_SETS); do \
		if [ "$$tags" = "untagged" ]; then flag=""; else flag="-tags=$$tags"; fi; \
		echo "==> gosec ($$tags)"; \
		gosec -quiet -exclude-generated $$flag ./... || exit 1; \
	done

## security-govulncheck: check dependencies against the Go vulnerability database
#
# Kept separate from gosec because it is not hermetic: it needs network access and
# consults a database that changes independently of this repository, so an
# unchanged commit can begin failing the day a CVE is published against a
# dependency.
security-govulncheck:
	@echo "==> govulncheck"
	govulncheck ./...

## test: run the unit tests (alias for test-units)
test: test-units
	@echo "unit tests only; run 'make test-all' to run every defined test suite"

## test-all: run every test suite defined by the project
test-all: test-units

## test-units: run the in-process unit and collaboration tests under the race detector
test-units:
	go test -race ./...
