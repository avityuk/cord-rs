#!/usr/bin/env ruby
# frozen_string_literal: true

# Used by ci.yml's lint job: every action and reusable workflow that the
# workflows in .github/workflows use must be pinned to a full commit SHA
# (#60), not a tag or branch its owner could move. Reads the `uses` values
# of jobs and steps from the parsed YAML, so quoting and flow mappings don't
# matter. Allowed:
#   owner/repo[/path]@<40 hex digits>  (with the version in a comment)
#   ./path                             (in this repository: the checkout
#                                       already fixes its revision)
#   docker://image@sha256:<digest>
require "yaml"

SHA_PIN = %r{\A[^@\s]+@[0-9a-f]{40}\z}
DOCKER_PIN = %r{\Adocker://[^@\s]+@sha256:[0-9a-f]{64}\z}

def pinned?(ref)
  ref.start_with?("./") || SHA_PIN.match?(ref) || DOCKER_PIN.match?(ref)
end

dir = ARGV.fetch(0, ".github/workflows")
unpinned = []
Dir.glob(File.join(dir, "*.{yml,yaml}")).sort.each do |file|
  workflow = YAML.safe_load(File.read(file), aliases: true) || {}
  jobs = workflow.is_a?(Hash) ? workflow["jobs"] : nil
  next unless jobs.is_a?(Hash)

  jobs.each do |id, job|
    next unless job.is_a?(Hash)

    refs = []
    refs << ["jobs.#{id}", job["uses"]] if job.key?("uses")
    Array(job["steps"]).each_with_index do |step, i|
      refs << ["jobs.#{id}.steps[#{i}]", step["uses"]] if step.is_a?(Hash) && step.key?("uses")
    end
    refs.each do |where, ref|
      unpinned << [file, where, ref.to_s] unless pinned?(ref.to_s)
    end
  end
end

unpinned.each do |file, where, ref|
  puts "::error file=#{file}::#{where} uses #{ref}: pin it to a full commit SHA, " \
       "e.g. uses: owner/action@<sha> # v1.2.3"
end
puts "#{unpinned.size} unpinned of the actions in #{dir}" unless unpinned.empty?
exit(unpinned.empty? ? 0 : 1)
