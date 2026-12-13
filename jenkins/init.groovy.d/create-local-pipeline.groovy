import jenkins.model.Jenkins
import org.jenkinsci.plugins.workflow.cps.CpsFlowDefinition
import org.jenkinsci.plugins.workflow.job.WorkflowJob

Jenkins j = Jenkins.get()
File pipelineFile = new File('/workspace/Jenkinsfile')
if (!pipelineFile.isFile()) {
    throw new IllegalStateException("Missing local pipeline file: ${pipelineFile}")
}

WorkflowJob job = j.getItem('fuse_snn_lnn')
if (job == null) {
    job = j.createProject(WorkflowJob, 'fuse_snn_lnn')
}
job.getBuilds().each { run ->
    if (run.isBuilding()) {
        run.doStop()
    }
}
job.setDefinition(new CpsFlowDefinition(pipelineFile.getText('UTF-8'), true))
job.save()

File marker = new File(j.rootDir, 'local-pipeline-first-run.done')
if (!marker.exists()) {
    marker.text = 'scheduled once\n'
    job.scheduleBuild2(0)
}
